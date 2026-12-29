from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

load_dotenv()

# Test basic connectivity
try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    response = llm.invoke("Hello, this is a test message.")
    print("✅ LangChain-Gemini integration working correctly")
    print(f"Response: {response.content}")

except Exception as e:
    print(f"❌ Setup issue detected: {e}")