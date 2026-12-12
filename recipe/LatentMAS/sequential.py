"""Batched LatentMAS recurrence with valid-token masks, positions and decoding."""


def forward(manager, task):
    tasks = task if isinstance(task, list) else [task]
    names = list(manager.agents)
    for agent in manager.agents.values():
        agent.batched = True
    for index, name in enumerate(names):
        agent = manager.agents[name]
        if name == 'receiver':
            manager.prepare(name, tasks)
            answer = manager.answer(name)
            return answer if isinstance(task, list) else answer[0]
        with agent.capture():
            manager.prepare(name, tasks, skip_logits=True)
            for _ in range(manager.latent_steps):
                aligned = manager.bridges['relay'].align(agent.hidden)
                agent.emit('bridge_compute', flops=2 * aligned.numel() * aligned.shape[-1])
                agent.step(inputs_embeds=aligned, phase='latent')
        # Retain original padding zeros with the cache; Agent.step computes
        # positions from cumulative valid counts, not physical storage width.
        if manager.latent_steps == 0 and names[index + 1] == 'receiver':
            # Reference zero-latent ablation: the receiver gets no communicated prefix, so no edge is charged.
            agent.reset()
            continue
        manager.communicate(name, names[index + 1], 'relay', kind='kv', operation='kv', release_sender=True)
