def build_math_prompt(question: str) -> str:

    return f"""Solve the following math problem.

Show your reasoning clearly.

Finish your response with a line in this format:

Final Answer: <your numerical answer>

Problem:
{question}
"""