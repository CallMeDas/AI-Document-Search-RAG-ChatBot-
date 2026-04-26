from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

loader = PyPDFLoader('documents/deeplearning.pdf')

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50
)

chunks = splitter.split_documents(docs)

print(f'Loaded: {len(chunks)} chunks')

embeddings = MistralAIEmbeddings()

vectorstores = FAISS.from_documents(chunks, embeddings)

retriever = vectorstores.as_retriever(search_kwargs={"k": 3})


llm = ChatMistralAI(model = 'mistral-small-latest')


prompt = ChatPromptTemplate.from_messages([
    ('system', ''' Your a helpfull AI assistant.
     you can use this context : {context}
     if there is no answer from the pdf then say: I could not find '''),
    ('human', '''{question}''')
])

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

chain =     {
        "context": retriever | format_docs,
        "question": lambda x: x
    } | prompt | llm 


class Query(BaseModel):
    question : str


@app.get('/')
def home():
    return {"message": "Rag"}

@app.post('/ask')
def ask(query : Query):
    response = chain.invoke(query.question)
    return{"answer": response.content}



