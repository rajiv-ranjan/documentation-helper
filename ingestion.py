import asyncio
import os
import ssl
from typing import List

import certifi
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from logger import (Colors, log_error, log_header, log_info, log_success,
                    log_warning)

load_dotenv()

# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=False,
    chunk_size=50,
    retry_min_seconds=10,
)

# Create the Pinecone index if it doesn't exist yet
_pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
_index_name = os.getenv("LANGCHAIN_DOC_INDEX")
if _index_name not in [idx.name for idx in _pc.list_indexes()]:
    log_info(f"Pinecone index '{_index_name}' not found — creating it now...")
    _pc.create_index(
        name=_index_name,
        dimension=1536,  # text-embedding-3-small output dimension
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    log_success(f"Pinecone index '{_index_name}' created successfully.")

pinecone_store = PineconeVectorStore(index_name=_index_name, embedding=embeddings)
chroma_store = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

tavily_crawl = TavilyCrawl()


async def index_to_pinecone(documents: List[Document], batch_size: int = 500):
    """Index documents into Pinecone in batches."""
    log_header("PINECONE STORAGE PHASE")
    log_info(
        f"Pinecone: Preparing to add {len(documents)} documents",
        Colors.DARKCYAN,
    )

    batches = [documents[i: i + batch_size] for i in range(0, len(documents), batch_size)]
    log_info(f"Pinecone: Split into {len(batches)} batches of up to {batch_size} docs each")

    async def add_batch(batch: List[Document], batch_num: int):
        try:
            await pinecone_store.aadd_documents(batch)
            log_success(f"Pinecone: Batch {batch_num}/{len(batches)} added ({len(batch)} docs)")
        except Exception as e:
            log_error(f"Pinecone: Batch {batch_num} failed — {e}")
            return False
        return True

    results = await asyncio.gather(
        *[add_batch(batch, i + 1) for i, batch in enumerate(batches)],
        return_exceptions=True,
    )
    successful = sum(1 for r in results if r is True)
    if successful == len(batches):
        log_success(f"Pinecone: All {successful}/{len(batches)} batches succeeded")
    else:
        log_warning(f"Pinecone: {successful}/{len(batches)} batches succeeded")


async def index_to_chroma(documents: List[Document], batch_size: int = 500):
    """Index documents into Chroma in batches."""
    log_header("CHROMA STORAGE PHASE")
    log_info(
        f"Chroma: Preparing to add {len(documents)} documents",
        Colors.DARKCYAN,
    )

    batches = [documents[i: i + batch_size] for i in range(0, len(documents), batch_size)]
    log_info(f"Chroma: Split into {len(batches)} batches of up to {batch_size} docs each")

    async def add_batch(batch: List[Document], batch_num: int):
        try:
            await chroma_store.aadd_documents(batch)
            log_success(f"Chroma: Batch {batch_num}/{len(batches)} added ({len(batch)} docs)")
        except Exception as e:
            log_error(f"Chroma: Batch {batch_num} failed — {e}")
            return False
        return True

    results = await asyncio.gather(
        *[add_batch(batch, i + 1) for i, batch in enumerate(batches)],
        return_exceptions=True,
    )
    successful = sum(1 for r in results if r is True)
    if successful == len(batches):
        log_success(f"Chroma: All {successful}/{len(batches)} batches succeeded")
    else:
        log_warning(f"Chroma: {successful}/{len(batches)} batches succeeded")


async def main():
    """Main async function to orchestrate the entire process."""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(
        "🔍 TavilyCrawl: Starting to crawl documentation from https://python.langchain.com/",
        Colors.PURPLE,
    )

    tavily_crawl_results = tavily_crawl.invoke(
        input={
            "url": "https://python.langchain.com/",
            "extract_depth": "advanced",
            "instructions": "Documentation relevant to ai agents",
            "max_depth": 5,
        }
    )
    if tavily_crawl_results.get("error"):
        log_error(f"TavilyCrawl: {tavily_crawl_results['error']}")
        return
    else:
        log_success(
            f"TavilyCrawl: Successfully crawled {len(tavily_crawl_results)} URLs"
        )

    all_docs = []
    for item in tavily_crawl_results["results"]:
        log_info(f"TavilyCrawl: Crawled {item['url']}")
        all_docs.append(
            Document(
                page_content=item["raw_content"],
                metadata={"source": item["url"]},
            )
        )

    # Split documents into chunks
    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"✂️  Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents"
    )

    # Index into Pinecone and Chroma concurrently
    await asyncio.gather(
        index_to_pinecone(splitted_docs, batch_size=500),
        index_to_chroma(splitted_docs, batch_size=500),
    )

    log_header("PIPELINE COMPLETE")
    log_success("🎉 Documentation ingestion pipeline finished successfully!")
    log_info("📊 Summary:", Colors.BOLD)
    log_info(f"   • Pages crawled: {len(tavily_crawl_results)}")
    log_info(f"   • Documents extracted: {len(all_docs)}")
    log_info(f"   • Chunks created: {len(splitted_docs)}")


if __name__ == "__main__":
    asyncio.run(main())
