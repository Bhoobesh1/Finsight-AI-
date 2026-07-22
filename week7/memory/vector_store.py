import os, sys, json, numpy as np
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import faiss
    FAISS_AVAILABLE=True
except ImportError:
    FAISS_AVAILABLE=False

client=OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
BASE_DIR=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTOR_DIR=os.path.join(BASE_DIR,"vector_store")
INDEX_PATH=os.path.join(VECTOR_DIR,"faiss_index.bin")
METADATA_PATH=os.path.join(VECTOR_DIR,"metadata.json")
EMBEDDING_DIM=1536

def _get_embedding(text):
    r=client.embeddings.create(model="text-embedding-3-small",input=text[:8000])
    return np.array(r.data[0].embedding,dtype=np.float32)

def _load_index():
    os.makedirs(VECTOR_DIR,exist_ok=True)
    if os.path.exists(INDEX_PATH) and os.path.exists(METADATA_PATH):
        index=faiss.read_index(INDEX_PATH)
        with open(METADATA_PATH,"r") as f: metadata=json.load(f)
        return index, metadata
    return faiss.IndexFlatL2(EMBEDDING_DIM), []

def _save_index(index, metadata):
    os.makedirs(VECTOR_DIR,exist_ok=True)
    faiss.write_index(index,INDEX_PATH)
    with open(METADATA_PATH,"w") as f: json.dump(metadata,f,indent=2)

def store_report(symbol, report_text):
    if not FAISS_AVAILABLE: return False
    try:
        vec=_get_embedding(f"Stock: {symbol}\n\n{report_text}")
        index,metadata=_load_index()
        index.add(vec.reshape(1,-1))
        metadata.append({"symbol":symbol,"stored_at":datetime.utcnow().isoformat(),
            "report_preview":report_text[:300],"report_full":report_text[:2000]})
        _save_index(index,metadata)
        return True
    except Exception as e:
        print(f"[VectorStore] ERROR: {e}"); return False

def search_similar_reports(query, symbol=None, top_k=3):
    if not FAISS_AVAILABLE: return []
    try:
        index,metadata=_load_index()
        if index.ntotal==0: return []
        qv=_get_embedding(query)
        _,indices=index.search(qv.reshape(1,-1),top_k*2)
        results=[]
        for idx in indices[0]:
            if idx==-1 or idx>=len(metadata): continue
            e=metadata[idx]
            if symbol and e["symbol"]!=symbol: continue
            results.append(e)
            if len(results)>=top_k: break
        return results
    except: return []

def get_index_stats():
    if not FAISS_AVAILABLE: return {"total_reports":0,"symbols_covered":[]}
    try:
        index,metadata=_load_index()
        return {"total_reports":index.ntotal,
                "symbols_covered":list({m["symbol"] for m in metadata})}
    except: return {"total_reports":0,"symbols_covered":[]}
