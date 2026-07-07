from typing import List
from shared_functions import perform_similarity_search
from model.llm_service import generate_llm_rag_response, generate_llm_comparison

def show_enhanced_rag_help():
    """Display help information for enhanced RAG chatbot"""
    print("\nENHANCED RAG CHATBOT HELP")
    print("=" * 45)
    print("This chatbot uses Google Gemini to understand your")
    print("   food preferences and provide intelligent recommendations.")
    print("\nHow to get the best recommendations:")
    print("  * Be specific: 'healthy Italian pasta under 350 calories'")
    print("  * Mention preferences: 'spicy comfort food for cold weather'")
    print("  * Include context: 'light breakfast for busy morning'")
    print("  * Ask about benefits: 'protein-rich foods for workout recovery'")
    print("\nSpecial features:")
    print("  * Vector similarity search finds relevant foods")
    print("  * AI analysis provides contextual explanations")
    print("  * Detailed nutritional and cuisine information")
    print("  * Smart comparison between different preferences")
    print("\nCommands:")
    print("  * 'compare' - AI-powered comparison of two queries")
    print("  * 'help' - Show this help menu")
    print("  * 'quit' - Exit the chatbot")
    print("\nTips for better results:")
    print("  * Use natural language - talk like you would to a friend")
    print("  * Mention dietary restrictions or preferences")
    print("  * Include meal timing (breakfast, lunch, dinner)")
    print("  * Specify if you want healthy, comfort, or indulgent options")

def handle_enhanced_rag_query(collection, query: str, conversation_history: List[str]):
    """Handle user query with enhanced RAG approach using Google Gemini"""
    print(f"\nSearching vector database for: '{query}'...")
    
    # Perform similarity search with more results for better context
    search_results = perform_similarity_search(collection, query, 3)
    
    if not search_results:
        print("Bot: I couldn't find any food items matching your request.")
        print("      Try describing what you're in the mood for with different words!")
        return
    
    print(f"Found {len(search_results)} relevant matches")
    print("Generating AI-powered response...")
    
    # Generate enhanced RAG response using Google Gemini
    ai_response = generate_llm_rag_response(query, search_results)
    
    print(f"\nBot: {ai_response}")
    
    # Show detailed results for reference
    print(f"\nSearch Results Details:")
    print("-" * 45)
    for i, result in enumerate(search_results[:3], 1):
        print(f"{i}. {result['food_name']}")
        print(f"   {result['cuisine_type']} | {result['food_calories_per_serving']} cal | {result['similarity_score']*100:.1f}% match")
        if i < min(3, len(search_results)):
            print()

def handle_enhanced_comparison_mode(collection):
    """Enhanced comparison between two food queries using LLM"""
    print("\nENHANCED COMPARISON MODE")
    print("   Powered by AI Analysis")
    print("-" * 35)
    
    query1 = input("Enter first food query: ").strip()
    query2 = input("Enter second food query: ").strip()
    
    if not query1 or not query2:
        print("Please enter both queries for comparison")
        return
    
    print(f"\nAnalyzing '{query1}' vs '{query2}' with AI...")
    
    # Get results for both queries
    results1 = perform_similarity_search(collection, query1, 3)
    results2 = perform_similarity_search(collection, query2, 3)
    
    # Generate AI-powered comparison
    comparison_response = generate_llm_comparison(query1, query2, results1, results2)
    
    print(f"\nAI Analysis: {comparison_response}")
    
    # Show side-by-side results
    print(f"\nDETAILED COMPARISON")
    print("=" * 60)
    print(f"{'Query 1: ' + query1[:20] + '...' if len(query1) > 20 else 'Query 1: ' + query1:<30} | {'Query 2: ' + query2[:20] + '...' if len(query2) > 20 else 'Query 2: ' + query2}")
    print("-" * 60)
    
    max_results = max(len(results1), len(results2))
    for i in range(min(max_results, 3)):
        left = f"{results1[i]['food_name']} ({results1[i]['similarity_score']*100:.0f}%)" if i < len(results1) else "---"
        right = f"{results2[i]['food_name']} ({results2[i]['similarity_score']*100:.0f}%)" if i < len(results2) else "---"
        print(f"{left[:30]:>30} | {right[:30]}")

def enhanced_rag_food_chatbot(collection):
    """Enhanced RAG-powered conversational food chatbot with Google Gemini"""
    print("\n" + "="*70)
    print("ENHANCED RAG FOOD RECOMMENDATION CHATBOT")
    print("   Powered by Google Gemini")
    print("="*70)
    print("Ask me about food recommendations using natural language!")
    print("\nExample queries:")
    print("  * 'I want something spicy and healthy for dinner'")
    print("  * 'What Italian dishes do you recommend under 400 calories?'")
    print("  * 'I'm craving comfort food for a cold evening'")
    print("  * 'Suggest some protein-rich breakfast options'")
    print("\nCommands:")
    print("  * 'help' - Show detailed help menu")
    print("  * 'compare' - Compare recommendations for two different queries")
    print("  * 'quit' - Exit the chatbot")
    print("-" * 70)
    
    conversation_history = []
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if not user_input:
                print("Bot: Please tell me what kind of food you're looking for!")
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nBot: Thank you for using the Enhanced RAG Food Chatbot!")
                print("      Hope you found some delicious recommendations! Goodbye!")
                break
            
            elif user_input.lower() in ['help', 'h']:
                show_enhanced_rag_help()
            
            elif user_input.lower() in ['compare']:
                handle_enhanced_comparison_mode(collection)
            
            else:
                # Process the food query with enhanced RAG
                handle_enhanced_rag_query(collection, user_input, conversation_history)
                conversation_history.append(user_input)
                
                # Keep conversation history manageable
                if len(conversation_history) > 5:
                    conversation_history = conversation_history[-3:]
                
        except KeyboardInterrupt:
            print("\n\nBot: Goodbye! Hope you find something delicious! Goodbye!")
            break
        except Exception as e:
            print(f"Bot: Sorry, I encountered an error: {e}")
