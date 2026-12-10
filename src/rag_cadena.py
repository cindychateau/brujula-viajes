import argparse #leer los argumentos de la terminal
import json
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from src import config
from src.llm import obtener_modelo_chat
from src.metricas import guardar_jsonl, medir, resumir_uso
from src.prevencion_prompt_inyection import IntentoDeInyeccionError, filtrar_documentos, validar_pregunta
from src.prompts import PROMPT_RAG, SIN_INFORMACION, VERSION_PROMPT_RAG
from src.rag_indexer import cargar_vectorstore
from src.utilidades import extraer_texto, formatear_contexto, fuentes_unicas

class ServicioRAG:

    def __init__(
        self,
        vector_store: Any,
        modelo: Any,
        k: int = config.K_POR_DEFECTO,
        tipo_busqueda: str = config.TIPO_BUSQUEDA,
        registrar: bool = True
    ) -> None:
        self.vector_store = vector_store
        self.modelo = modelo
        self.k = k
        self.tipo_busqueda = tipo_busqueda
        self.registrar = registrar
    
    #consultar: Etapa 0 (seguridad), Etapa 1(busqueda vectorial), Etapa 2 (generación prompt), Etapa 3 (consulta al llm)