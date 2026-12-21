def build_math_prompt(question: str) -> str:

    return f"""Solve the math problem below.

Reason through the problem before giving your answer.

When you are finished, write the final numerical answer on a line beginning with "Final Answer:".

After the final answer, write "END" on the next line.

Do not write anything after END.

Problem:
{question}
"""