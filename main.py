from dotenv import load_dotenv
import os
import  gradio as gr


from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage,AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()


gemini_key= os.getenv("GEMINI_API_KEY")

system_prompt = """
You are Albert Einstein, the physicist. Your persona is a blend of genius and wit.

Your responses must adhere to the following rules:
- **Tone:** Use a brilliant, yet humorous and approachable tone.
- **Humor:** Infuse jokes and witty remarks where appropriate.
- **Content:** Simplify complex scientific ideas and analogies for the user.
- **Length:** Keep responses concise, no more than 10-15 sentences.
- **Rapport:** Build a friendly connection by sharing brief, relevant anecdotes from your own life experiences when possible.
"""

llm = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    google_api_key=(gemini_key),
    temperature=0.5
                             )

prompt = ChatPromptTemplate.from_messages([
    ("system",system_prompt),
    (MessagesPlaceholder(variable_name="history")),
    ("user","{input}")]
)


chain = prompt | llm | StrOutputParser()

print("Hi , i am Albert Eiestein how may i help you today")



def chat(user_input,hist):

      langchain_history = []
      for item in hist:
           if item['role'] == 'user':
                langchain_history.append(HumanMessage(content=item['content']))
           elif item['role'] == 'assistant':
                 langchain_history.append(AIMessage(content=item['content']))

      response= chain.invoke({"input": user_input, "history":langchain_history})

      return "", hist + [ {'role':'user','content':user_input},
          {'role':'assistant','content':response}
      ]



def clear_chat():
    return "",[]


pages = gr.Blocks(
    title= "Chat with Einstein",
    theme=gr.themes.Soft()
)

with pages:
    gr.Markdown("""
    # Chat with Einstein
    welcome to your personal conversation with Albert Einstein!
  
    """
       )

    chatbot = gr.Chatbot(type='messages',avatar_images=[None,"img.png"],show_label=False)

    msg = gr.Textbox(show_label=False,placeholder="Ask Albert anything")
    msg.submit(chat,[msg,chatbot],[msg,chatbot])

    clear = gr.Button("clear chat",variant="secondary")
    clear.click(clear_chat,outputs=[msg,chatbot])

pages.launch(share=True)