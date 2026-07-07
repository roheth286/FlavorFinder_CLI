import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from typing import List, Dict

# Relative import when model directory is in sys.path / imported from main script in root
from model.context_helper import (
    prepare_context_for_llm, 
    generate_fallback_response, 
    generate_simple_comparison
)

# 1. Load the API key from the .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# 2. Configure the Gemini API client using the new SDK
client = genai.Client(api_key=api_key)

# 3. Model configurations
generation_config = types.GenerateContentConfig(
    max_output_tokens=400,
    temperature=0.7
)

def test_llm_connection() -> bool:
    """Test LLM connection to check if API key works"""
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents='Hello'
        )
        return bool(response and response.text)
    except Exception as e:
        print(f"LLM connection error: {e}")
        return False

def generate_llm_rag_response(query: str, search_results: List[Dict]) -> str:
    """Generate response using Google Gemini with retrieved context"""
    try:
        # Prepare context from search results
        context = prepare_context_for_llm(query, search_results)
        
        # Build the prompt for the LLM
        prompt = f'''You are a helpful food recommendation assistant. A user is asking for food recommendations, and I've retrieved relevant options from a food database.

User Query: "{query}"

Retrieved Food Information:
{context}

Please provide a helpful, short response that:
1. Acknowledges the user's request
2. Recommends 2-3 specific food items from the retrieved options
3. Explains why these recommendations match their request
4. Includes relevant details like cuisine type, calories, or health benefits
5. Uses a friendly, conversational tone
6. Keeps the response concise but informative

Response:'''

        # Generate response using Google Gemini new SDK
        generated_response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=generation_config
        )
        
        # Extract the generated text
        if generated_response and generated_response.text:
            response_text = generated_response.text.strip()
            
            # If response is too short, provide a fallback
            if len(response_text) < 50:
                return generate_fallback_response(query, search_results)
            
            return response_text
        else:
            return generate_fallback_response(query, search_results)
            
    except Exception as e:
        print(f"LLM Error: {e}")
        return generate_fallback_response(query, search_results)

def generate_llm_comparison(query1: str, query2: str, results1: List[Dict], results2: List[Dict]) -> str:
    """Generate AI-powered comparison between two queries"""
    try:
        context1 = prepare_context_for_llm(query1, results1[:3])
        context2 = prepare_context_for_llm(query2, results2[:3])
        
        comparison_prompt = f'''You are analyzing and comparing two different food preference queries. Please provide a thoughtful comparison.

Query 1: "{query1}"
Top Results for Query 1:
{context1}

Query 2: "{query2}"
Top Results for Query 2:
{context2}

Please provide a short comparison that:
1. Highlights the key differences between these two food preferences
2. Notes any similarities or overlaps
3. Explains which query might be better for different situations
4. Recommends the best option from each query
5. Keeps the analysis concise but insightful

Comparison:'''

        generated_response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=comparison_prompt,
            config=generation_config
        )
        
        if generated_response and generated_response.text:
            return generated_response.text.strip()
        else:
            return generate_simple_comparison(query1, query2, results1, results2)
            
    except Exception as e:
        return generate_simple_comparison(query1, query2, results1, results2)
