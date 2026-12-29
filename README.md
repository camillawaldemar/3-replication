# Lost in the Middle replication

Scripts and results for Assignment 3, Build-A-Replication. The paper is Liu et al. (2024): https://doi.org/10.1162/tacl_a_00638

- `run_test.py`: asks the questions and saves the answers
- `check_drops.py`: tests whether the drops are statistically significant
- `results`: the full test with 500 questions
- `results_first_trial`: the first trial with 5 questions, before the models were told to answer in one short sentence
- `original_materials`: data, prompts and scoring from https://github.com/nelson-liu/lost-in-the-middle (MIT license)

API keys are not included. To run the test, put `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` in a file called `.env`.
