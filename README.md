# Local RAG Application with LangChain, FAISS, and Hugging Face

A local **Retrieval-Augmented Generation (RAG)** application built with **Python**, **LangChain**, **FAISS**, and **Hugging Face models**.

This project demonstrates how to build a document-based question answering system that downloads PDF documents, processes them into searchable chunks, stores them in a vector database, retrieves relevant context, and generates answers using a language model.

---

## Project Overview

This application uses a Retrieval-Augmented Generation pipeline to answer questions based on U.S. Census PDF reports.

Instead of relying only on a language model’s general knowledge, the system retrieves relevant document sections first and then uses those sections as context to generate a more grounded answer.

The project covers the full RAG workflow:

1. Downloading PDF documents
2. Loading and parsing PDFs
3. Splitting documents into smaller chunks
4. Creating text embeddings
5. Storing embeddings in a FAISS vector database
6. Retrieving relevant document chunks
7. Generating answers with a Hugging Face language model
8. Returning source documents for transparency

---

## Key Features

- PDF document loading with LangChain
- Automatic document downloading from public U.S. Census sources
- Text chunking using `RecursiveCharacterTextSplitter`
- Embedding generation with Hugging Face sentence transformers
- Vector search with FAISS
- Retrieval-based question answering
- Custom prompt template for controlled answers
- Source document retrieval for answer verification
- Environment variable support using `.env`

---

## Tech Stack

- **Python**
- **LangChain**
- **FAISS**
- **Hugging Face Hub**
- **Hugging Face Sentence Transformers**
- **PyPDF**
- **NumPy**
- **python-dotenv**
- **Jupyter Notebook**

---

## Project Structure

```text
local-rag-application/
│
├── rag-app-local.ipynb     # Main notebook containing the RAG pipeline
├── requirements.txt        # Project dependencies
├── .gitignore              # Ignored files and folders
└── README.md               # Project documentation
```

---

## How the RAG Pipeline Works

### 1. Download PDF Documents

The notebook downloads multiple public PDF reports from the U.S. Census website and stores them locally inside a `us_census/` folder.

```python
os.makedirs("us_census", exist_ok=True)
```

The downloaded PDFs are used as the knowledge base for the RAG application.

---

### 2. Load PDF Files

The project uses LangChain’s `PyPDFDirectoryLoader` to load all PDF files from the local directory.

```python
loader = PyPDFDirectoryLoader("./us_census/")
docs_before_split = loader.load()
```

---

### 3. Split Documents into Chunks

Large documents are split into smaller chunks to make retrieval more efficient and accurate.

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=50
)
```

This improves the ability of the retriever to find focused and relevant context.

---

### 4. Generate Embeddings

The project uses Hugging Face embeddings to convert text chunks into numerical vectors.

```python
model_name="sentence-transformers/all-MiniLM-L6-v2"
```

These embeddings allow the system to compare the meaning of the user query with the document chunks.

---

### 5. Store Embeddings in FAISS

The generated embeddings are stored in a FAISS vector database.

```python
vectorstore = FAISS.from_documents(docs_after_split, huggingface_embeddings)
```

FAISS enables fast similarity search over the embedded document chunks.

---

### 6. Retrieve Relevant Context

When a question is asked, the retriever finds the most relevant document chunks.

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)
```

---

### 7. Generate an Answer

The retrieved chunks are passed to a Hugging Face language model using LangChain’s `RetrievalQA` chain.

The prompt instructs the model to answer only using the provided context and avoid making up information.

---

## Example Question

```text
What are the trends in median household income across different states in the United States between 2021 and 2022?
```

The system retrieves relevant U.S. Census document sections and generates an answer based on the retrieved context.

---

## Requirements

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

---

## Environment Variables

This project uses the Hugging Face Hub API.

Create a `.env` file in the project root and add your token:

```env
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
```

The `.env` file should not be pushed to GitHub.

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/mhditani/local-rag-application.git
cd local-rag-application
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your Hugging Face token

Create a `.env` file and add:

```env
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
```

### 4. Open the notebook

```bash
jupyter notebook rag-app-local.ipynb
```

Then run the notebook cells from top to bottom.

---

## What I Learned

Through this project, I practiced:

- Building a complete RAG pipeline
- Loading and processing PDF documents
- Splitting long documents into retrievable chunks
- Creating vector embeddings
- Using FAISS for semantic search
- Connecting LangChain retrievers with language models
- Designing prompts for grounded question answering
- Returning source documents to improve transparency

---

## Future Improvements

Possible improvements include:

- Adding a Gradio or Streamlit user interface
- Saving and reloading the FAISS index
- Supporting multiple document folders
- Adding file upload functionality
- Improving prompt formatting
- Adding answer citations in the final response
- Using a stronger instruction-tuned model
- Deploying the application as a web app

---

## Why This Project Matters

RAG is one of the most important patterns in modern AI applications. It allows language models to answer questions using external documents instead of relying only on pre-trained knowledge.

This project shows how AI systems can be made more practical, grounded, and useful for document-based search and question answering.

---

## Author

Created by Mohammad Itani
