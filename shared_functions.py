import chromadb
from chromadb.utils import embedding_functions
import json
import re
import numpy as np  
from typing import List, Dict

def load_food_data(file_path: str) -> List[Dict]:
    """Load food data from JSON file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            food_data = json.load(file)
        
        # Ensure each item has required fields and normalize the structure
        for i, item in enumerate(food_data):
            # Normalize food_id to string
            if 'food_id' not in item:
                item['food_id'] = str(i + 1)
            else:
                item['food_id'] = str(item['food_id'])
            
            # Ensure required fields exist
            if 'food_ingredients' not in item:
                item['food_ingredients'] = []
            if 'food_description' not in item:
                item['food_description'] = ''
            if 'cuisine_type' not in item:
                item['cuisine_type'] = 'Unknown'
            if 'food_calories_per_serving' not in item:
                item['food_calories_per_serving'] = 0
            
            # Extract taste features from nested food_features if available
            if 'food_features' in item and isinstance(item['food_features'], dict):
                taste_features = []
                for key, value in item['food_features'].items():
                    if value:
                        taste_features.append(str(value))
                item['taste_profile'] = ', '.join(taste_features)
            else:
                item['taste_profile'] = ''
        
        print(f"Successfully loaded {len(food_data)} food items from {file_path}")
        return food_data
        
    except Exception as e:
        print(f"Error loading food data: {e}")
        return []

client=chromadb.Client()

def create_similarity_search_collection(collection_name: str, collection_metadata: dict = None):
    
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    
    return client.create_collection(
        name=collection_name,
        metadata=collection_metadata,
        configuration={
	        "hnsw": {"space": "cosine"},
	        "embedding_function": sentence_transformer_ef
	    }
    )

def populate_similarity_collection(collection, food_items: List[Dict]):
    documents = []
    metadatas = []
    ids = []
    
    for i, food in enumerate(food_items):
        # 1. Build a descriptive paragraph for search matches
        parts = [
            f"Name: {food['food_name']}.",
            f"Description: {food.get('food_description', '')}.",
            f"Ingredients: {', '.join(food.get('food_ingredients', []))}.",
            f"Cuisine: {food.get('cuisine_type', 'Unknown')}.",
            f"Cooking method: {food.get('cooking_method', '')}."
        ]
        
        taste = food.get('taste_profile')
        if taste:
            parts.append(f"Taste and features: {taste}.")
            
        health = food.get('food_health_benefits')
        if health:
            parts.append(f"Health benefits: {health}.")
            
        nutrition = food.get('food_nutritional_factors')
        if nutrition:
            # Simple loop to format the dictionary into a list of strings
            nutrition_list = []
            for key, value in nutrition.items():
                nutrition_list.append(f"{key}: {value}")
            nutrition_str = ", ".join(nutrition_list)
            parts.append(f"Nutrition: {nutrition_str}.")
            
        text = " ".join(parts)
        
        # 2. Generate a unique ID (checking the ids list directly)
        base_id = str(food.get('food_id', i))
        unique_id = base_id
        counter = 1
        while unique_id in ids:
            unique_id = f"{base_id}_{counter}"
            counter += 1
        
        # 3. Add to lists
        documents.append(text)
        ids.append(unique_id)
        metadatas.append({
            "name": food["food_name"],
            "cuisine_type": food.get("cuisine_type", "Unknown"),
            "ingredients": ", ".join(food.get("food_ingredients", [])),
            "calories": food.get("food_calories_per_serving", 0),
            "description": food.get("food_description", ""),
            "cooking_method": food.get("cooking_method", ""),
            "health_benefits": food.get("food_health_benefits", ""),
            "taste_profile": food.get("taste_profile", "")
        })
        
    # 4. Save to ChromaDB
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print(f"Added {len(food_items)} food items to collection")

def perform_similarity_search(collection, query: str, n_results: int = 5) -> List[Dict]:
    """Perform similarity search and return formatted results"""
    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
        if not results or not results['ids'] or len(results['ids'][0]) == 0:
            return []
        
        formatted_results = []
        for i in range(len(results['ids'][0])):
            # Calculate similarity score (1 - distance)
            similarity_score = 1 - results['distances'][0][i]
            
            result = {
                'food_id': results['ids'][0][i],
                'food_name': results['metadatas'][0][i]['name'],
                'food_description': results['metadatas'][0][i]['description'],
                'cuisine_type': results['metadatas'][0][i]['cuisine_type'],
                'food_calories_per_serving': results['metadatas'][0][i]['calories'],
                'similarity_score': similarity_score,
                'distance': results['distances'][0][i]
            }
            formatted_results.append(result)
        
        return formatted_results
        
    except Exception as e:
        print(f"Error in similarity search: {e}")
        return []

def perform_filtered_similarity_search(collection, query: str, cuisine_filter: str = None, 
                                     max_calories: int = None, n_results: int = 5) -> List[Dict]:
    # 1. Build a list of filters based on what inputs the user gave
    filters = []
    if cuisine_filter:
        filters.append({"cuisine_type": cuisine_filter})
    if max_calories:
        filters.append({"calories": {"$lte": max_calories}})
        
    # 2. Combine the filters for ChromaDB
    if len(filters) == 0:
        where_clause = None
    elif len(filters) == 1:
        where_clause = filters[0]
    else:
        where_clause = {"$and": filters}
        
    # 3. Query the collection
    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_clause
        )
        
        # If there are no results, return an empty list
        if not results or not results.get("ids"):
            return []
            
        ids_list = results["ids"][0]
        if len(ids_list) == 0:
            return []
            
        metadatas_list = results["metadatas"][0]
        distances_list = results["distances"][0]
        
        # 4. Format the results into a clean list of dictionaries
        formatted_results = []
        for i in range(len(ids_list)):
            metadata = metadatas_list[i]
            distance = distances_list[i]
            similarity_score = 1 - distance
            
            result = {
                'food_id': ids_list[i],
                'food_name': metadata['name'],
                'food_description': metadata['description'],
                'cuisine_type': metadata['cuisine_type'],
                'food_calories_per_serving': metadata['calories'],
                'similarity_score': similarity_score,
                'distance': distance
            }
            formatted_results.append(result)
            
        return formatted_results
        
    except Exception as e:
        print(f"Error in filtered search: {e}")
        return []



