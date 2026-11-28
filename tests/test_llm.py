from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import get_settings

settings = get_settings()

llm = ChatGoogleGenerativeAI(
    model=settings.llm_model,
    api_key=settings.llm_api_key,
    temperature=0,
    max_retries=1,
)
print(llm.invoke("Say hello in one sentence.").content)