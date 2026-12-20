def build_math_prompt(question: str) -> str:

    return f"""Solve the following math problem.

Show your reasoning clearly.

At the end, give your final numerical answer exactly in this format:

Final Answer: <number>
END

Problem:
{question}
"""