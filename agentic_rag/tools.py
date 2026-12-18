import json
import os
import re
from datetime import datetime
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tavily import TavilyClient

load_dotenv()

CURRENT_PATH = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(CURRENT_PATH, "data", "chroma_store")
os.makedirs(CHROMA_PATH, exist_ok=True)

embedding_model = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
vectorstore = Chroma(
    collection_name="agentic_rag_store",
    embedding_function=embedding_model,
    persist_directory=CHROMA_PATH,
)


def load_web_page(url: str) -> str:
    """WebBaseLoader로 웹 페이지 본문을 로드하고 불필요한 공백을 정리한다."""
    loader = WebBaseLoader(url, verify_ssl=False)
    docs = loader.load()
    content = "\n".join(doc.page_content for doc in docs)
    content = re.sub(r"\n{3,}", "\n\n", content)
    content = re.sub(r"\t{3,}", "\t", content)
    return content.strip()


@tool
def web_search(query: str) -> Tuple[list, str]:
    """Tavily를 사용해 웹 검색을 수행하고 결과를 JSON 파일로 저장한다."""
    client = TavilyClient()
    response = client.search(
        query=query,
        search_depth="advanced",
        include_raw_content=True,
    )
    results = response.get("results", [])

    for item in results:
        if not item.get("raw_content"):
            url = item.get("url", "")
            if url:
                try:
                    item["raw_content"] = load_web_page(url)
                except Exception:
                    item["raw_content"] = item.get("content", "")
            else:
                item["raw_content"] = item.get("content", "")

    data_dir = os.path.join(CURRENT_PATH, "data")
    os.makedirs(data_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y_%m%d_%H%M%S")
    resources_json_path = os.path.join(data_dir, f"resources_{timestamp}.json")

    with open(resources_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    return results, resources_json_path


def web_page_to_document(web_page: dict) -> Document:
    """웹 페이지 딕셔너리를 LangChain Document 객체로 변환한다."""
    raw_content = web_page.get("raw_content") or ""
    content = web_page.get("content") or ""
    page_content = raw_content if len(raw_content) >= len(content) else content

    return Document(
        page_content=page_content,
        metadata={
            "title": web_page.get("title", ""),
            "source": web_page.get("url", ""),
        },
    )


def web_page_json_to_documents(json_file: str) -> List[Document]:
    """저장된 웹 검색 결과 JSON 파일을 Document 리스트로 변환한다."""
    with open(json_file, "r", encoding="utf-8") as f:
        web_pages = json.load(f)
    return [web_page_to_document(page) for page in web_pages]


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> List[Document]:
    """Document 리스트를 지정된 청크 크기로 분할한다."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def documents_to_chroma(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> int:
    """기존 Chroma DB에 없는 신규 source URL 문서만 필터링해 적재한다."""
    existing_data = vectorstore._collection.get()
    existing_metadatas = existing_data.get("metadatas") or []
    existing_sources = {
        meta.get("source")
        for meta in existing_metadatas
        if isinstance(meta, dict) and meta.get("source")
    }

    new_docs = [
        doc
        for doc in documents
        if doc.metadata.get("source") not in existing_sources and doc.page_content.strip()
    ]
    if not new_docs:
        return 0

    splits = split_documents(new_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if splits:
        vectorstore.add_documents(splits)
    return len(splits)


def add_web_pages_json_to_chroma(
    json_file: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> int:
    """JSON 파일의 웹 문서를 읽어 Chroma DB에 적재한다."""
    docs = web_page_json_to_documents(json_file)
    return documents_to_chroma(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


@tool
def retrieve(query: str, top_k: int = 5) -> List[Document]:
    """Chroma 벡터 DB에서 query와 관련된 문서를 top_k개 검색한다."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    return retriever.invoke(query)
