"""Prompt text for the evaluation protocols."""



def problem(task):
    text = task.inputs['question']
    if 'choices' in task.inputs:
        text += '\n' + '\n'.join(f'{k}. {v}' for k, v in task.inputs['choices'].items())
    return text


def ending(benchmark):
    if benchmark == 'gsm8k':
        return 'End with a separate line in the format #### <final numeric answer>.'
    if benchmark in ('arc', 'medqa'):
        return r'End with the letter of your chosen option in \boxed{}, for example \boxed{A}.'
    if benchmark == 'mmlu-redux':
        return 'End with Answer: followed by the letter of your chosen option.'
    if benchmark in ('humaneval', 'mbpp'):
        return ('End with the complete Python function and any required imports in a Python code block. '
                'Preserve the required function signature.')
    return r'End with the final mathematical answer in \boxed{}.'


def information(task, role, medium, *, full_context=False, sender_instruction='report'):
    if role != 'receiver' or full_context:
        contexts = task.inputs.get('contexts', {})
        docs = contexts.get(role, [])
        if full_context:
            docs = [doc for group in contexts.values() for doc in group]
        documents = '\n\n'.join(
            f"Document {i}: {d.get('title', d.get('section', ''))}\n{d['text']}"
            for i, d in enumerate(docs, 1)
        )
        if role != 'receiver':
            if sender_instruction == 'qa':
                return ('Instruction: Answer the question based on the context passage.\n\n'
                        f'Documents:\n{documents}')
            return (f'Documents:\n{documents}\n\n'
                    'Inspect only these private documents. Preserve names, numbers, relationships, '
                    'and uncertainty in an evidence report for another agent. '
                    'You do not have the question or the other sender\'s documents. '
                    'Do not invent a question or provide a final answer.')
        return (f'Documents:\n{documents}\n\nQuestion: {task.inputs["question"]}\n\n'
                'Answer the question using the documents and explain your reasoning.\n'
                'End with "Answer: <answer>". If the documents are insufficient, use "Answer: Unanswerable".')
    context = ('The preceding messages contain evidence reports from independent agents.\n\n'
               if medium == 'text' else '')
    return (context + f'Question: {task.inputs["question"]}\n\n'
            'Answer using the preceding context and explain your reasoning.\n'
            'End with "Answer: <answer>". If the context is insufficient, use "Answer: Unanswerable".')


def sequential(task, role, medium, benchmark):
    question = problem(task)
    if role == 'planner':
        return ('You are a Planner Agent. Design a clear, step-by-step plan for solving the question.\n\n'
                f'Question:\n{question}\n\nIdentify the key facts, constraints, and intermediate steps.\n'
                'Write a concise plan. Do not produce the final answer.')
    context = {
        'text': "The preceding text contains the earlier agents' plans and feedback.",
        'context': "Continue from the preceding context, which carries the earlier agents' planning and review.",
    }[medium]
    if role == 'critic':
        instruction = 'You are a Critic Agent. Review the preceding plan for correctness and completeness.'
        action = ('Identify errors, unsupported assumptions, and missing steps.\n'
                  'Summarize the plan and give concrete feedback for improving it.\n'
                  'Do not produce the final answer.')
    elif role == 'refiner':
        instruction = 'You are a Refiner Agent. Improve the plan using the preceding critique.'
        action = ('Resolve the identified problems and produce a clear, corrected step-by-step plan.\n'
                  'Keep the plan sufficient for the final solver. Do not produce the final answer.')
    else:
        instruction = ('You are the Judger Agent, the final solver in a '
                       'planner -> critic -> refiner -> judger workflow.')
        action = ('Use the preceding plan and feedback as references. Check them against the question\n'
                  'and correct any mistakes. Solve the problem step by step.\n' + ending(benchmark))
    return f'{instruction}\n{context}\n\nQuestion:\n{question}\n\n{action}'


def fusion(task, benchmark):
    text = f'Question:\n{problem(task)}\n\n'
    return text + 'Solve the problem step by step.\n' + ending(benchmark)
