from src.prompts import (
    ANSWER_PROMPT,
    ENTITY_PROMPT,
    JUDGE_PROMPT,
    ROUTER_PROMPT_COT,
    ROUTER_PROMPT_FEWSHOT,
    ROUTER_PROMPT_ZEROSHOT,
)

PROMPTS = [
    ROUTER_PROMPT_ZEROSHOT,
    ROUTER_PROMPT_FEWSHOT,
    ROUTER_PROMPT_COT,
    ENTITY_PROMPT,
    ANSWER_PROMPT,
    JUDGE_PROMPT,
]


def test_at_least_three_prompts_with_system_role_and_variables():
    assert len(PROMPTS) >= 3
    for prompt in PROMPTS:
        roles = [type(m).__name__ for m in prompt.messages]
        assert "SystemMessagePromptTemplate" in roles
        assert prompt.input_variables


def test_router_prompts_have_output_format():
    for prompt in (ROUTER_PROMPT_ZEROSHOT, ROUTER_PROMPT_FEWSHOT, ROUTER_PROMPT_COT):
        system = prompt.messages[0].prompt.template
        assert '"route"' in system
        assert "faq" in system and "ticket" in system


def test_few_shot_router_has_at_least_three_examples():
    system = ROUTER_PROMPT_FEWSHOT.messages[0].prompt.template
    assert system.count("Usuario:") >= 3


def test_judge_and_entity_request_json():
    assert "JSON" in JUDGE_PROMPT.messages[0].prompt.template
    assert "JSON" in ENTITY_PROMPT.messages[0].prompt.template
