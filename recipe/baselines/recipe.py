from latentcommbench.core import Bridge, Manager, Message
from latentcommbench.core.workflows import sampling_seeds


class Single(Manager):
    """Receiver-only baseline, optionally with all private evidence."""
    supports_batch = True

    def __init__(self, *args, full_context=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.full_context = full_context

    def prompt(self, task, agent, *, full_context=None):
        return super().prompt(task, agent, full_context=(
            self.full_context if full_context is None else full_context
        ))

    def forward(self, task):
        self.prepare("receiver", task)
        return self.answer()


class Text(Manager):
    """Generate text messages and pass accumulated history to the next role."""
    supports_batch = True
    message_medium = "text"

    def __init__(self, agents, *, sender_temperature=None, **kwargs):
        super().__init__(agents, {"text": Bridge()}, **kwargs)
        self.sender_decoding = (dict(self.decoding) if sender_temperature is None else
                                dict(temperature=sender_temperature, top_p=1.0))

    def sequential(self, task):
        names = list(self.agents)
        history = []
        for index, name in enumerate(names):
            agent = self.agents[name]
            text = self.prompt(task, name)
            if history:
                prefix = "\n\n".join(f"[{role.title()}]\n{{message_{i}}}"
                                     for i, role in enumerate(names[:index]))
                text = ([prefix + "\n\n" + item for item in text] if isinstance(text, list)
                        else prefix + "\n\n" + text)
            agent.prefill(text, history)
            if index == len(names) - 1:
                return self.answer(name)
            agent.generate(max_new_tokens=self.sender_tokens, compact=True, **self.sender_decoding,
                           seeds=sampling_seeds(task, self.seed, name))
            history.append(Message(text=agent.text))
            # A relay carries the accumulated outputs, counted once on each edge.
            values = [message.text for message in history]
            agent.text = (["\n\n".join(f'[{role.title()}]\n{value}' for role, value in zip(names, row))
                           for row in zip(*values)] if isinstance(task, list) else
                          "\n\n".join(f'[{role.title()}]\n{value}' for role, value in zip(names, values)))
            self.communicate(name, names[index + 1], 'text', kind='text',
                             operation='text', release_sender=True)

    def forward(self, task):
        if self.workflow == "sequential":
            return self.sequential(task)
        messages = []
        for name, agent in self.agents.items():
            if name == "receiver":
                continue
            self.prepare(name, task)
            agent.generate(max_new_tokens=self.sender_tokens, compact=True, **self.sender_decoding,
                           seeds=sampling_seeds(task, self.seed, name))
            message = self.communicate(
                name, "receiver", "text", kind="text", operation="text", release_sender=True
            )
            messages.append(message.text)
        receiver = self.agents["receiver"]
        text = self.prompt(task, "receiver")
        prefix = '\n\n'.join(f'[Sender {i + 1}]\n{{message_{i}}}' for i in range(len(messages))) + '\n\n'
        text = ([prefix + item for item in text] if isinstance(text, list) else prefix + text)
        receiver.prefill(text, [Message(text=message) for message in messages])
        return self.answer()
