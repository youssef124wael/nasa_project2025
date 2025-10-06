from langchain_community.llms import LlamaCpp
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain

llm = LlamaCpp(
    model_path="./mistral/mistral-7b-instruct-v0.1.Q2_K.gguf",
    temperature=0.75,
    max_tokens=512,
    top_p=0.9,
    n_ctx=2048,
)

template = """
You are a helpful assistant that summarizes information for people in space biology research.
You have some information to assist you in responding to the user.

Information:
{information}

User Input:
{inputs}
"""
prompt_template = PromptTemplate.from_template(template)
chain = LLMChain(llm=llm, prompt=prompt_template)

def generate_response(prompt: str, information: str):
    response = chain.invoke({"information": information, "inputs": prompt})
    return response["text"]
