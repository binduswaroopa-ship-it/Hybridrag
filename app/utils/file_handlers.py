import os
from pypdf import PdfReader
import docx2txt
from langchain_core.documents import Document

class FileHandler:
    """
    Utility class dedicated to validating, parsing, and converting uploaded 
    raw bytes files into standardized LangChain Document frameworks.
    """
    
    @staticmethod
    def extract_text(file_path: str, filename: str) -> list[Document]:
        """
        Reads file structures and converts contents into a unified list of Document structures.
        """
        ext = os.path.splitext(filename)[1].lower()
        documents = []
        
        if ext == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
            documents.append(Document(
                page_content=text, 
                metadata={"source": filename, "page": 1}
            ))
            
        elif ext == ".pdf":
            reader = PdfReader(file_path)
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text and text.strip():
                    documents.append(Document(
                        page_content=text,
                        metadata={"source": filename, "page": page_num}
                    ))
                    
        elif ext == ".docx":
            text = docx2txt.process(file_path)
            if text and text.strip():
                # Word files don't naturally yield structured native page numbers cleanly via text processor
                documents.append(Document(
                    page_content=text,
                    metadata={"source": filename, "page": 1}
                ))
        else:
            raise ValueError(f"Unsupported document file extension type: {ext}")
            
        return documents