from langfuse.decorators import observe
from typing import List, Dict, Any
from groq import Groq
from src.config import settings


class RAGGenerator:
    def __init__(self):
        # Initialize the native Groq client
        self.client = Groq(api_key=settings.GROQ_API_KEY)
        self.model = settings.LLM_MODEL

    def _format_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """
        Formats the retrieved documents into a clean string for the prompt.
        Injects the citation_id so the LLM knows exactly which document is which.
        """
        context_parts = []
        for doc in retrieved_docs:
            # Resulting format:
            # [doc:1]
            # The actual text of the document goes here...
            formatted_doc = f"{doc['citation_id']}\n{doc['text']}"
            context_parts.append(formatted_doc)

        return "\n\n".join(context_parts)

    @observe(name="LLM_Generation")
    def generate_answer(self, query: str, retrieved_docs: List[Dict[str, Any]]) -> str:
        """
        Builds the prompt and calls the Groq API to generate a grounded answer.
        """
        if not retrieved_docs:
            return "I don't have enough information to answer this question based on the provided documents."

        formatted_context = self._format_context(retrieved_docs)

        # SYSTEM PROMPT: Here we define the persona and strict rules.
        system_prompt = (
            "You are an expert AI assistant focused on accuracy and factual grounding.\n"
            "Answer the user's question using ONLY the provided Context Documents.\n\n"
            "CITATION RULES (MANDATORY):\n"
            "1. Every claim or fact in your response MUST end with the citation tag of the document it came from.\n"
            "2. Use the exact format [doc:X]. For example: 'The company's revenue grew by 20% [doc:1].'\n"
            "3. If the answer is not contained in the documents, say 'I don't have enough information' and stop.\n"
            "4. Never hallucinate or invent citations."
        )

        # USER PROMPT: We inject the formatted context and the actual question.
        user_prompt = (
            f"Context Documents:\n{formatted_context}\n\nUser Question: {query}"
        )

        print(f"Calling Groq LLM ({self.model})...")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,  # 0.0 means deterministic, low creativity, high factual adherence
            max_tokens=1024,
        )

        return response.choices[0].message.content
