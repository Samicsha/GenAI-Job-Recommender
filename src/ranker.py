from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')  # small, fast, good for this use case

def rank_jobs_by_similarity(resume_text, jobs, top_k=10):
    if not jobs:
        return []

    # Build a text string per job (title + company + location, whatever fields exist)
    job_texts = [f"{j.get('title','')} at {j.get('companyName','')} {j.get('location','')}" for j in jobs]

    # Embed resume and jobs
    resume_embedding = model.encode([resume_text])
    job_embeddings = model.encode(job_texts)

    # Build FAISS index (L2 distance)
    dimension = job_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(job_embeddings).astype('float32'))

    # Search for nearest jobs to the resume embedding
    distances, indices = index.search(np.array(resume_embedding).astype('float32'), top_k)

    ranked_jobs = [jobs[i] for i in indices[0] if i < len(jobs)]
    return ranked_jobs