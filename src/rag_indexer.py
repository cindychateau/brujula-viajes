import argparse #lee las opciones que se escriben en la terminal. python3 src/rag_indexer.py --reiniciar
import hashlib #"huellas" -> IDs
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter #función dividir chunks
from langchain_google_genai import GoogleGenerativeAIEmbeddings #Embeddings de Gemini
from langchain_chroma import Chroma #Vector Store
from langchain_core.documents import Document #Documento

from src import config # carga .env (load_dotenv)

CARPETA_CORPUS = str(config.CARPETA_CORPUS)
CARPETA_DB = str(config.CARPETA_VECTORSTORE)
MODELO_EMBEDDINGS = config.MODELO_EMBEDDINGS

class VectorStoreVacio(Exception):
    """
    Crea una excepción para avisar que todavía no hay nada en el corpus
    """

def cargar_documentos(carpeta=CARPETA_CORPUS):
    documentos = []

    for nombre in sorted(os.listdir(carpeta)):
        if not nombre.endswith(".txt"):
            continue # Ignoro cualquier archivo que no sea txt
        
        ruta = os.path.join(carpeta, nombre) #"docs/corpus" + "politica_viajes.txt"
        with open(ruta, "r", encoding="utf-8") as f:
            contenido = f.read()
        
        documentos.append(Document(page_content=contenido, metadata={"fuente": nombre}))
        print(f"Cargado: {nombre} ({len(contenido)} caracteres)")
    
    return documentos

def verificar_integridad(chunks, corpus_original):
    vacios = [i for i, c in enumerate(chunks) if not c.page_content.strip()] #guarda los indices de los chunks vacíos

    textos = [c.page_content for c in chunks] #guarda la lista de textos

    hay_duplicados = len(textos) != len(set(textos))

    if vacios:
        raise ValueError(f"Se detectaron chunks vacíos en los índices: {vacios}")
    
    if hay_duplicados:
        print("Advertencia: Se detectaron chunks duplicados.")
    
    #Total de caracteres de chunks vs corpus original
    total_chars_chunks = sum(len(c.page_content) for c in chunks)
    total_chars_corpus = sum(len(d) for d in corpus_original)

    print(f"Integridad | Chunks: {len(chunks)} | Caracteres (corpus/chunks): {total_chars_corpus} / {total_chars_chunks}")