class Manager:
    """Own a recipe's roles, communication links and per-run lifecycle.
    
    Args:
        agents (dict): Insertion-ordered role-to-Agent mapping. Several sequential
            recipes execute this order, with ``receiver`` last.
        bridges (dict | None): Link names to Bridge objects; checkpoints use these names.
        max_new_tokens (int): Final-answer generation budget.
        sender_tokens (int): Intermediate-agent generation budget.
        temperature (float): Default text sampling temperature; zero is greedy.
        top_p (float): Nucleus cutoff for stochastic text generation.
        observer (Callable | None): Callable consuming model, generation and communication events.
        workflow (str): Built-in prompt/workflow selection (sequential, information,
            fusion or single). Recipes decide which ones they implement.
        benchmark (str | None): Answer-format selector; falls back to task metadata.
        seed (int): Stable seed used by workflow-specific sampling.
    
    This is deliberately not an nn.Module: optimizing a bridge must not switch
    frozen models into training mode. Subclasses implement ``forward`` in Python.
    The default rejects lists (``supports_batch=False``), but accepts private
    contexts (``supports_private_evidence=True``); set both capabilities explicitly."""
    supports_private_evidence = True
    supports_batch = False

    def __init__(
        self,
        agents,
        bridges=None,
        *,
        max_new_tokens=256,
        sender_tokens=128,
        temperature=0.0,
        top_p=1.0,
        observer=None,
        workflow=None,
        benchmark=None,
        seed=0,
    ):
        self.agents, self.bridges = agents, bridges or {}
        self.max_new_tokens, self.sender_tokens = max_new_tokens, sender_tokens
        self.decoding = dict(temperature=temperature, top_p=top_p)
        self.observer = observer
        self.workflow, self.benchmark, self.seed = workflow, benchmark, seed
        # Every runner, training and check entry selects a workflow; untemplated prompts are not supported.
        if workflow not in ('sequential', 'information', 'fusion', 'single'):
            raise ValueError(f'Unknown workflow: {workflow}')
        for name, agent in agents.items():
            agent.name, agent.observer = name, observer

    def reset(self):
        """State management: clear each agent's and bridge's conversation state."""
        for item in (*self.agents.values(), *self.bridges.values()):
            item.reset()

    def run(self, task):
        """Execute one independent example or batch with guaranteed state cleanup.
        
        Args:
            task (Task | list[Task]): Model-visible inputs. A list requires the recipe
                to declare ``supports_batch=True``.
        
        Returns:
            result (str | list[str]): Prediction text, preserving input order for a batch.
        
        Resets agents/bridges before execution and in a finally block. Batch mode is
        set on every agent. Does not enter no_grad or inference_mode: evaluation owns
        that choice, while training can reuse differentiable recipe components."""
        self.reset()
        self.task = task
        if isinstance(task, list):
            if not self.supports_batch:
                raise ValueError(
                    f"{type(self).__module__} does not support batched evaluation"
                )
            for agent in self.agents.values():
                agent.batched = True
        try:
            return self.forward(task)
        finally:
            self.reset()

    def forward(self, task):
        """Recipe computation: define the sequence of sending, transformation and answering."""
        raise NotImplementedError

    def communicate(
        self, source, target, link, *, kind, operation, release_sender=False, **selection
    ):
        """Send through the bridge, report payload sizes and install the receiver's state."""
        sender = self.agents[source]
        message = sender.send(kind, **selection)
        transformed = self.deliver(message, source, target, link, operation=operation)
        if release_sender:
            # Drop sender-owned state; receiver references and autograd retain live tensors.
            sender.reset()
        return transformed

    def deliver(self, message, source, target, link, *, operation=None):
        """Apply a bridge, account for one logical edge, and optionally receive it.
        
        Args:
            message (Message): Already constructed sender payload.
            source (str): Sender role in ``agents``.
            target (str): Receiver role in ``agents``.
            link (str): Bridge name in ``bridges``.
            operation (str | None): Agent.receive operation; None only transforms/counts.
        
        Returns:
            result (Message): Transformed payload, available for explicit prompt insertion.
        
        Counts logical bytes even when both agents share storage in one process.
        Bridge placement determines which side of the transform crosses the boundary.
        Broadcasts must call this once per edge. No transport service is involved."""
        sender, receiver = self.agents[source], self.agents[target]
        bridge = self.bridges[link]
        transformed = bridge(message, sender=sender, receiver=receiver)
        # Logical payload only; bridge placement determines which message crosses the boundary.
        if self.observer is not None:
            self.observer(
                dict(
                    kind="communication",
                    source=source,
                    target=target,
                    link=link,
                    source_payload_bytes=message.nbytes,
                    transformed_payload_bytes=transformed.nbytes,
                    communication_payload_bytes=(
                        message if bridge.placement == "receiver" else transformed
                    ).nbytes,
                    **transformed.info.get("cost", {}),
                )
            )
        if operation is not None:
            receiver.receive(transformed, operation=operation)
        return transformed

    message_medium = "context"
    private_sender_instruction = 'report'

    def prepare(self, name, task, **forward_kwargs):
        """Prefill the current protocol, including an incoming message or KV continuation."""
        agent = self.agents[name]
        agent.prefill(self.prompt(task, name), **forward_kwargs)

    def prompt(self, task, agent, *, full_context=False):
        """Format roles, questions and visible evidence without tokenization or model calls."""
        if isinstance(task, list):
            return [
                self.prompt(item, agent, full_context=full_context) for item in task
            ]
        if 'messages' in task.inputs:
            return task.inputs['messages']
        from . import prompts

        benchmark = self.benchmark or task.inputs.get("benchmark")
        if self.workflow == "information":
            return prompts.information(task, agent, self.message_medium, full_context=full_context,
                                       sender_instruction=self.private_sender_instruction)
        if self.workflow == "sequential":
            return prompts.sequential(task, agent, self.message_medium, benchmark)
        return prompts.fusion(task, benchmark)

    def answer(self, agent="receiver"):
        """Compute the final answer with shared decoding settings and batch compaction."""
        from .workflows import sampling_seeds

        return self.agents[agent].generate(
            max_new_tokens=self.max_new_tokens, compact=True, **self.decoding,
            seeds=sampling_seeds(self.task, self.seed, agent, 0) if hasattr(self, 'task') else None,
        )
