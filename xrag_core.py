import httpx
import json
import config
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

class XRAGSystem:
    def __init__(self):
        self.embedding_func = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
        self.db = Chroma(persist_directory=config.DB_PATH, embedding_function=self.embedding_func)

    def merge_neighbors(self, docs):
        """
        Merges overlapping chunks to create clean, readable context.
        """
        if not docs: return []

        # Sort by Source -> Page -> Start Index
        try:
            docs.sort(key=lambda x: (
                x['metadata'].get('source', ''), 
                x['metadata'].get('page', 0), 
                x['metadata'].get('start_index', 0)
            ))
        except:
            return docs

        merged_docs = []
        current_doc = docs[0]

        for i in range(1, len(docs)):
            next_doc = docs[i]
            
            curr_meta = current_doc['metadata']
            next_meta = next_doc['metadata']
            
            if next_doc['content'].strip() in current_doc['content'].strip(): #If content is identical (or nearly), skip 'next_doc' entirely.
                continue

            is_same_source = curr_meta.get('source') == next_meta.get('source')
            is_same_page = curr_meta.get('page') == next_meta.get('page')
            
            c_start = curr_meta.get('start_index', 0)
            n_start = next_meta.get('start_index', 0)
            
            is_neighbor = (n_start > c_start) and (n_start - c_start < len(current_doc['content']) + 100)

            if is_same_source and is_same_page and is_neighbor:
                text1 = current_doc['content']
                text2 = next_doc['content']
                
                overlap_marker = text2[:50] 
                if overlap_marker in text1: #Simple overlap smoothing: append only the new part of text2
                    new_content = text2.split(overlap_marker, 1)[-1]
                    current_doc['content'] = text1 + new_content
                else:
                    current_doc['content'] = text1 + " " + text2  # Fallback: Just join with space
                
                current_doc['score'] = max(current_doc['score'], next_doc['score'])
            else:
                merged_docs.append(current_doc)
                current_doc = next_doc

        merged_docs.append(current_doc)
        return merged_docs

    def retrieve_and_score(self, query, k=15):
        results = self.db.similarity_search_with_score(query, k=k)
        
        raw_docs = []
        seen_content = set()
        
        for doc, score in results:
            similarity = max(0, 1 - score)
            
            # pre-Filter duplicates immediately
            clean_content = doc.page_content.strip()
            if clean_content in seen_content:
                continue
            seen_content.add(clean_content)

            if similarity > config.SIMILARITY_THRESHOLD:
                raw_docs.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": similarity
                })
        
        final_docs = self.merge_neighbors(raw_docs)
        
        return final_docs

    def deep_find(self, obj, keys):
        """Recursively searches for any of the keys in a nested dictionary."""
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in keys and isinstance(v, str):
                    return v
                # Recurse if the value is another dict (e.g., "data": { ... })
                if isinstance(v, dict):
                    found = self.deep_find(v, keys)
                    if found: return found
        return None

    def query(self, user_query):
        # Retrieve
        docs = self.retrieve_and_score(user_query)
        
        if not docs:
            return {
                "answer": "Insufficient evidence.", 
                "confidence_score": 0.0, 
                "evidence": []
            }

        # Build Context
        context_str = "\n".join([
            f"[Source {i+1}] (Sim: {d['score']:.2f})\n{d['content']}" 
            for i, d in enumerate(docs)
        ])

        # Construct Payload (OpenAI Compatible)
        system_prompt = """
        You are an AI auditor. Answer strictly based on the provided sources.

        You MUST output a single JSON object.
        No markdown. No comments. No extra text.

        Schema:
        {
        "answer": string, ONLY INSERT A STRING HERE, NOT ANOTHER OBJECT.
        "sources": number[],
        "reasoning": string,
        "confidence_score": number
        }}
        """

        payload = {
            "model": config.LLM_MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"QUESTION: {user_query}\nSOURCES:\n{context_str}"}
            ],
            "temperature": config.LLM_MODEL_TEMP,
            "max_tokens": 512,
            "response_format": {"type": "json_object"}
        }
        
        headers = {"Authorization": f"Bearer {config.API_KEY}"}

        try:
            response = httpx.post(config.LLM_API_URL, json=payload, headers=headers, timeout=60.0)
            response.raise_for_status()
            
            content = response.json()['choices'][0]['message']['content']
            
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = {"answer": content, "confidence_score": 0.0, "sources": []}

            # Sanitation (needed for weaker models): look for keys anywhere in the JSON
            target_keys = ["answer", "summary", "response", "result", "content", "text"]
            
            # Check top level first
            found_answer = None
            for key in target_keys:
                if key in parsed and isinstance(parsed[key], str):
                    found_answer = parsed[key]
                    break
            
            if not found_answer:
                found_answer = self.deep_find(parsed, target_keys) # If not found, search deeply)
            
            if not found_answer:
                found_answer = str(parsed) # Dump text if all else fails

            # Finalize
            avg_sim = sum(d['score'] for d in docs) / len(docs)
            
            llm_conf = parsed.get('confidence_score', 0.5)
            if not isinstance(llm_conf, (int, float)):
                 llm_conf = 0.8 if found_answer else 0.0

            final_conf = (avg_sim + float(llm_conf)) / 2
            
            return {
                "answer": found_answer,
                "sources": parsed.get("sources", []),
                "reasoning": parsed.get("reasoning", "Refer to source text."),
                "confidence_score": final_conf,
                "retrieval_score": avg_sim,
                "evidence": docs,
                "type": "answer"
            }
        except Exception as e:
            return {"answer": f"Error: {e}", "confidence_score": 0.0, "evidence": [], "type": "error"}