import os
import pandas as pd
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from trulens.core import TruSession
from trulens.core.otel.instrument import instrument
from trulens.otel.semconv.trace import SpanAttributes
from langchain_ollama.llms import OllamaLLM
from langchain_core.messages import HumanMessage, SystemMessage
import os
import numpy as np
from trulens.core import Metric
from trulens.core import Selector
from trulens.providers.litellm import LiteLLM
from trulens.apps.app import TruApp
from trulens.dashboard import run_dashboard

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
db_location = "./chrome_ipl_db"
collection_name = "ipl_data"
key = os.getenv("API_KEY")

add_documents = not os.path.exists(db_location)
if add_documents:
    documents = []
    ids = []
    df= pd.read_csv("ipl_match_data.csv")
    
    for i, row in df.iterrows():
        row_data = f"{row['match_type']} Match {i+2}: {row['team1']} vs {row['team2']} on {row['date']}. Winner: {row['winner']}. Margin: {row['result_margin']} {row['method']}. Player of the match {row['player_of_match']}"
        # League Match 5: Rajasthan Royals vs Sunrisers Hyderabad on 02-04-2023. Winner: Rajasthan Royals. Margin: 72.0 nan. Player of the match JC Buttler'
        doc = Document(page_content=row_data, metadata={"match_id": i+1})
        if i == 0:
            documents = [doc]
        else:
            documents.append(doc)
vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=db_location,
        embedding_function=embeddings
    )

if add_documents:
    vector_store.add_documents(documents=documents)

session = TruSession()
session.reset_database()

oai_client = OllamaLLM(model="llama3.1:8b")


class RAG:
    def __init__(self, model_name: str = "llama3.1:8b"):
        self.model_name = model_name

    @instrument(
        span_type=SpanAttributes.SpanType.RETRIEVAL,
        attributes={
            SpanAttributes.RETRIEVAL.QUERY_TEXT: "query",
            SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: "return",
        },
    )
    def retrieve(self, query: str) -> list:
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        results = retriever.invoke(input=query)
        # results = vector_store.as_retriever().invoke(
        #     query_texts=query, n_results=5
        # )  # Get more results
        return [doc.page_content for doc in results]

    @instrument(span_type=SpanAttributes.SpanType.GENERATION)
    def generate_completion(self, query: str, context_list: list) -> str:
        """Generate answer from context with improved prompting."""
        if len(context_list) == 0:
            return "I don't have enough relevant information to answer this question."

        # Join context if it's a list
        context = (
            "\n---\n".join(context_list)
            if isinstance(context_list, list)
            else context_list
        )
        print(f"Context provided to LLM:\n{context}\n")

        messages = [
            SystemMessage(content="You are an expert in answering questions about Indian Premier League, an annual cricket event that happens every year in India with teams representing states in India."),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer using the matches context above:"),
        ]
        
        completion = oai_client.invoke(input=messages)
        return (
            completion
            if completion
            else "I don't have enough information to answer this question."
        )

    @instrument(
        span_type=SpanAttributes.SpanType.RECORD_ROOT,
        attributes={
            SpanAttributes.RECORD_ROOT.INPUT: "query",
            SpanAttributes.RECORD_ROOT.OUTPUT: "return",
        },
    )
    def query(self, query: str) -> str:
        context_list = self.retrieve(query=query)
        print(context_list)
        completion = self.generate_completion(
            query=query, context_list=context_list
        )
        return completion
    
os.environ["GROQ_API_KEY"] = key



# Import LiteLLM instead of OpenAI
from trulens.providers.litellm import LiteLLM
provider = LiteLLM(model_engine="groq/llama-3.3-70b-versatile")
# Define a groundedness metric - use simpler version that returns just score
f_groundedness = Metric(
    implementation=provider.groundedness_measure_with_cot_reasons,  # Use simple version (returns float)
    name="Groundedness",
    selectors={ 
        "source": Selector.select_context(collect_list=True),
        "statement": Selector.select_record_output(),
    },
)

# Question/answer relevance between overall question and answer.
f_answer_relevance = Metric(
    implementation=provider.relevance_with_cot_reasons,
    name="Answer Relevance",
    selectors={
        "prompt": Selector.select_record_input(),
        "response": Selector.select_record_output(),
    },
)

# Context relevance between question and each context chunk.
f_context_relevance = Metric(
    implementation=provider.context_relevance_with_cot_reasons,
    name="Context Relevance",
    selectors={
        "question": Selector.select_record_input(),
        "context": Selector.select_context(collect_list=False),
    },
    agg=np.mean,
)

rag = RAG(model_name="llama3.1:8b")

tru_rag = TruApp(
    rag,
    app_name="ipl_rag_app",
    app_version="v3",
    feedbacks=[f_groundedness, f_answer_relevance, f_context_relevance],
    session=session,
)

test_queries = [
    "How many player of the matches does Virat Kohli have?"
]

with tru_rag as recording:
    for query in test_queries:
        rag.query(query)

# Retrieve and display the evaluation metrics
print("Evaluation Results:")
print("=" * 50)
leaderboard = session.get_leaderboard()
print(leaderboard)

run_dashboard(session)