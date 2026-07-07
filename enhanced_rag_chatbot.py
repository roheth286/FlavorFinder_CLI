from shared_functions import *
from model.llm_service import test_llm_connection
from model.cli_interface import enhanced_rag_food_chatbot

# Global variables
food_items = []

def main():
    """Main function for enhanced RAG chatbot system"""
    try:
        print("Enhanced RAG-Powered Food Recommendation Chatbot")
        print("   Powered by Google Gemini & ChromaDB")
        print("=" * 55)
        
        # Load food data
        global food_items
        food_items = load_food_data('./FoodDataSet.json')
        print(f"Loaded {len(food_items)} food items")
        
        # Create collection for RAG system
        collection = create_similarity_search_collection(
            "enhanced_rag_food_chatbot",
            {'description': 'Enhanced RAG chatbot with Google Gemini integration'}
        )
        populate_similarity_collection(collection, food_items)
        print("Vector database ready")
        
        # Test LLM connection
        print("Testing LLM connection...")
        if test_llm_connection():
            print("LLM connection established")
        else:
            print("LLM connection failed")
            return
        
        # Start enhanced RAG chatbot
        enhanced_rag_food_chatbot(collection)
        
    except Exception as error:
        print(f"Error: {error}")

if __name__ == "__main__":
    main()
