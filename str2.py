import streamlit as st
import os
import requests
import json
import time
import re
from datetime import datetime, timedelta, date
from dotenv import load_dotenv
from openai import OpenAI
from dateutil import parser
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
import pandas as pd

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Travel Planner",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize APIs
@st.cache_resource
def initialize_apis():
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    return client, llm

client, llm = initialize_apis()

# API Configuration
RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY")
RAPIDAPI_HOST_HOTEL = os.getenv("RAPIDAPI_HOST_HOTEL")
RAPIDAPI_HOST_FLIGHT = os.getenv("RAPIDAPI_HOST_FLIGHT", "booking-com15.p.rapidapi.com")

HEADERS_HOTEL = {
    "x-rapidapi-key": RAPIDAPI_KEY,
    "x-rapidapi-host": RAPIDAPI_HOST_HOTEL
}

HEADERS_FLIGHT = {
    "x-rapidapi-key": RAPIDAPI_KEY,
    "x-rapidapi-host": RAPIDAPI_HOST_FLIGHT
}

# Budget Configuration
BUDGET_CONFIGS = {
    "basic": {
        "flight_class": "ECONOMY",
        "hotel_star_min": 2,
        "hotel_star_max": 3,
        "hotel_budget_per_night": {"min": 0, "max": 100},
        "daily_food_budget": 30,
        "activity_budget_multiplier": 0.8,
        "description": "Budget-friendly options with essential amenities"
    },
    "advance": {
        "flight_class": "ECONOMY",
        "hotel_star_min": 3,
        "hotel_star_max": 4,
        "hotel_budget_per_night": {"min": 80, "max": 250},
        "daily_food_budget": 60,
        "activity_budget_multiplier": 1.0,
        "description": "Mid-range comfort with good amenities"
    },
    "business": {
        "flight_class": "BUSINESS",
        "hotel_star_min": 4,
        "hotel_star_max": 5,
        "hotel_budget_per_night": {"min": 200, "max": 1000},
        "daily_food_budget": 120,
        "activity_budget_multiplier": 1.5,
        "description": "Premium experience with luxury amenities"
    }
}

# Travel Plan Model
class TravelPlan(BaseModel):
    origin_city: str = Field(description="Departure city")
    destination_city: str = Field(description="Destination city") 
    departure_date: str = Field(description="Departure date in YYYY-MM-DD format")
    return_date: str | None = Field(description="Return date in YYYY-MM-DD format or null for one-way", default=None)
    adults: int = Field(description="Number of adults", default=1)
    children: int = Field(description="Number of children", default=0)
    party_type: str = Field(description="Type of travelers: solo, family, or friends")
    budget_preference: str = Field(description="Budget level: basic, advance, or business")
    cabin_class: str = Field(description="Flight cabin class based on budget", default="ECONOMY")
    hotel_budget_min: float = Field(description="Minimum hotel budget per night based on budget level", default=0)
    hotel_budget_max: float = Field(description="Maximum hotel budget per night based on budget level", default=0)

# Initialize session state
def initialize_session_state():
    if 'travel_plan' not in st.session_state:
        st.session_state.travel_plan = None
    if 'airport_codes' not in st.session_state:
        st.session_state.airport_codes = None
    if 'flights' not in st.session_state:
        st.session_state.flights = []
    if 'hotels' not in st.session_state:
        st.session_state.hotels = []
    if 'packing_list' not in st.session_state:
        st.session_state.packing_list = None
    if 'itinerary' not in st.session_state:
        st.session_state.itinerary = None
    if 'budget_breakdown' not in st.session_state:
        st.session_state.budget_breakdown = None
    if 'step' not in st.session_state:
        st.session_state.step = 0

# Helper Functions (keeping all original logic)
def detect_travel_companions(user_input: str) -> dict:
    """Enhanced function to detect travel companions and party details"""
    user_lower = user_input.lower()
    
    companion_indicators = {
        'family': ['family', 'parents', 'mom', 'dad', 'mother', 'father', 'kids', 'children', 'son', 'daughter', 'spouse', 'husband', 'wife'],
        'friends': ['friends', 'buddy', 'buddies', 'mates', 'group'],
        'romantic': ['girlfriend', 'boyfriend', 'partner', 'fiancé', 'fiancée'],
        'siblings': ['sister', 'brother', 'sibling'],
        'colleagues': ['colleague', 'coworker', 'team', 'office']
    }
    
    number_patterns = [
        r'\b(\d+)\s*(?:people|persons|travelers|adults|members)\b',
        r'\bwe\s+(\d+)\b',
        r'\b(\d+)\s+of\s+us\b',
        r'\bgroup\s+of\s+(\d+)\b'
    ]
    
    detected_companions = []
    party_type = "solo"
    total_people = 1
    
    for category, keywords in companion_indicators.items():
        for keyword in keywords:
            if keyword in user_lower:
                detected_companions.append((category, keyword))
    
    for pattern in number_patterns:
        matches = re.findall(pattern, user_lower, re.IGNORECASE)
        if matches:
            total_people = int(matches[0])
            break
    
    if detected_companions:
        companion_types = [comp[0] for comp in detected_companions]
        
        if 'family' in companion_types or 'romantic' in companion_types:
            party_type = "family"
        elif 'friends' in companion_types or 'colleagues' in companion_types:
            party_type = "friends"
        elif 'siblings' in companion_types:
            party_type = "family"
    
    if detected_companions and total_people == 1:
        total_people = 2
    
    if any(phrase in user_lower for phrase in ['just me', 'by myself', 'solo trip', 'alone']):
        party_type = "solo"
        total_people = 1
    elif any(phrase in user_lower for phrase in ['my wife and i', 'me and my', 'with my']):
        total_people = 2
        if any(word in user_lower for word in ['wife', 'husband', 'girlfriend', 'boyfriend']):
            party_type = "family"
    
    return {
        'detected_companions': detected_companions,
        'party_type': party_type,
        'total_people': total_people,
        'needs_clarification': len(detected_companions) == 0 and total_people == 1
    }

def detect_budget_from_input(user_input: str) -> str:
    """Detect budget preference from user input"""
    budget_keywords = {
        "basic": ["budget", "cheap", "economy", "basic", "affordable", "low cost"],
        "advance": ["mid-range", "advance", "medium", "standard", "comfortable", "moderate"],
        "business": ["business", "luxury", "premium", "first class", "high-end", "expensive"]
    }
    
    user_lower = user_input.lower()
    
    for budget_type, keywords in budget_keywords.items():
        if any(keyword in user_lower for keyword in keywords):
            return budget_type
    
    return None

def main_llm_coordinator(user_input: str, budget_preference: str) -> TravelPlan:
    """Enhanced LLM coordinator with budget-aware parsing"""
    companion_info = detect_travel_companions(user_input)
    budget_config = BUDGET_CONFIGS[budget_preference]
    
    prompt = f"""
    You are an expert travel planning coordinator. Parse the user's travel request and extract comprehensive travel information.
    
    User input: "{user_input}"
    Selected Budget Level: {budget_preference}
    Budget Configuration: {budget_config}
    
    Companion Analysis:
    - Detected companions: {companion_info['detected_companions']}
    - Suggested party type: {companion_info['party_type']}
    - Suggested total people: {companion_info['total_people']}
    
    Please respond with ONLY valid JSON in this exact format:
    {{
        "origin_city": "<departure city>",
        "destination_city": "<destination city>", 
        "departure_date": "<YYYY-MM-DD format>",
        "return_date": "<YYYY-MM-DD format or null for one-way>",
        "adults": <number of adults based on companion analysis>,
        "children": <number of children>,
        "party_type": "<solo|family|friends based on companion analysis>",
        "budget_preference": "{budget_preference}",
        "cabin_class": "{budget_config['flight_class']}",
        "hotel_budget_min": {budget_config['hotel_budget_per_night']['min']},
        "hotel_budget_max": {budget_config['hotel_budget_per_night']['max']}
    }}
    
    Rules:
    - If dates are relative, convert to actual YYYY-MM-DD format
    - If return date not specified, set to null (not string "null")
    - Use companion analysis for adults count and party_type
    - Handle typos like "mew york" -> "new york"
    - Current date: {datetime.now().strftime('%Y-%m-%d')}
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        data = json.loads(response.choices[0].message.content)
        return TravelPlan(**data)
    except Exception as e:
        st.error(f"LLM parsing failed: {e}")
        return None

def llm_get_airport_code(city_name: str) -> dict:
    """Use LLM to get airport code for a city"""
    prompt = f"""Find the best airport for: '{city_name}'
    
    Respond with ONLY valid JSON:
    {{
        "code": "<3-letter IATA code>",
        "airport_name": "<Full airport name>",
        "city": "<City>",
        "country": "<Country>"
    }}"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        return json.loads(response.choices[0].message.content)
    except:
        return {"code": "UNK", "airport_name": "Unknown", "city": city_name, "country": "Unknown"}

def calculate_flight_budget_score(flight: dict, budget_preference: str) -> int:
    """Calculate a budget appropriateness score for flights"""
    cabin_scores = {
        "ECONOMY": {"basic": 1, "advance": 2, "business": 3},
        "PREMIUM_ECONOMY": {"basic": 4, "advance": 1, "business": 2},
        "BUSINESS": {"basic": 5, "advance": 4, "business": 1},
        "FIRST": {"basic": 6, "advance": 5, "business": 1}
    }
    
    cabin = flight.get('searched_cabin', 'ECONOMY')
    return cabin_scores.get(cabin, {}).get(budget_preference, 5)

def search_flights_budget_aware(origin_code: str, dest_code: str, depart_date: str, 
                               budget_preference: str, adults: int = 1, children: int = 0) -> list[dict]:
    """Budget-aware flight search"""
    cabin_priority = {
        "basic": ["ECONOMY"],
        "advance": ["ECONOMY", "PREMIUM_ECONOMY"],
        "business": ["BUSINESS", "FIRST", "PREMIUM_ECONOMY"]
    }
    
    all_flights = []
    
    for cabin_class in cabin_priority[budget_preference]:
        flights = search_flights(origin_code, dest_code, depart_date, cabin_class, adults, children)
        
        for flight in flights:
            flight['searched_cabin'] = cabin_class
            flight['budget_score'] = calculate_flight_budget_score(flight, budget_preference)
        
        all_flights.extend(flights)
        
        if budget_preference == "basic":
            break
    
    all_flights.sort(key=lambda x: (x.get('budget_score', 0), 
                                   float(x.get('price', 999999)) if x.get('price') != 'N/A' else 999999))
    
    return all_flights

def search_flights(origin_code: str, dest_code: str, depart_date: str, cabin: str = "ECONOMY", adults: int = 1, children: int = 0) -> list[dict]:
    """Original flight search function"""
    try:
        if not origin_code.endswith('.AIRPORT'):
            origin_code = f"{origin_code}.AIRPORT"
        if not dest_code.endswith('.AIRPORT'):
            dest_code = f"{dest_code}.AIRPORT"
        
        url = f"https://{RAPIDAPI_HOST_FLIGHT}/api/v1/flights/searchFlights"
        
        params = {
            "fromId": origin_code,
            "toId": dest_code,
            "departDate": depart_date,
            "pageNo": 1,
            "adults": adults,
            "children": "0%2C17" if children > 0 else "0%2C17",
            "sort": "BEST",
            "cabinClass": cabin.upper(),
            "currency_code": "USD"
        }
        
        time.sleep(2)
        
        resp = requests.get(url, headers=HEADERS_FLIGHT, params=params, timeout=30)
        
        if resp.status_code == 429:
            time.sleep(10)
            resp = requests.get(url, headers=HEADERS_FLIGHT, params=params, timeout=30)
        
        resp.raise_for_status()
        response_data = resp.json()
        
        return parse_flight_response(response_data)
        
    except Exception as e:
        st.error(f"Flight search error: {e}")
        return []

def parse_flight_response(data: dict) -> list[dict]:
    """Parse flight API response"""
    flights = []
    
    if not data.get("status"):
        return flights
        
    flight_data = data.get("data", {})
    offers = flight_data.get("flightOffers", [])
    
    for offer in offers:
        try:
            segments = offer.get("segments", [])
            if not segments:
                continue
                
            first_segment = segments[0]
            legs = first_segment.get("legs", [])
            if not legs:
                continue
                
            leg = legs[0]
            carriers = leg.get("carriersData", [])
            carrier_name = carriers[0].get("name", "Unknown") if carriers else "Unknown"
            
            flight_info = {
                "departure_time": leg.get("departureTime", ""),
                "arrival_time": leg.get("arrivalTime", ""),
                "from_code": first_segment.get("departureAirport", {}).get("code", ""),
                "to_code": first_segment.get("arrivalAirport", {}).get("code", ""),
                "carrier": carrier_name,
                "flight_number": leg.get("flightInfo", {}).get("flightNumber", ""),
                "duration_minutes": first_segment.get("totalTime", 0) // 60,
                "is_direct": len(segments) == 1 and len(legs) == 1,
                "stops": max(0, len(segments) - 1),
                "cabin_class": leg.get("cabinClass", "ECONOMY"),
                "price": offer.get("priceBreakdown", {}).get("total", {}).get("value", "N/A")
            }
            flights.append(flight_info)
            
        except Exception:
            continue
    
    return flights

# Hotel search functions (keeping all original logic)
def search_destination(query: str) -> str:
    """Enhanced destination search with better error handling"""
    try:
        url = f"https://{RAPIDAPI_HOST_HOTEL}/api/v1/hotels/searchDestination"
        params = {"query": query}
        
        resp = requests.get(url, headers=HEADERS_HOTEL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        
        if not data.get("status"):
            return None
        
        results = data.get("data", [])
        if not results:
            return None
        
        return results[0]["dest_id"]
        
    except Exception as e:
        st.error(f"Destination search failed: {e}")
        return None

def extract_price_value(price_str: str) -> float:
    """Extract numeric price value from price string"""
    if not price_str or price_str == "Price not available":
        return None
    
    price_match = re.search(r'(\d+(?:\.\d+)?)', price_str.replace(',', ''))
    if price_match:
        return float(price_match.group(1))
    return None

def calculate_trip_duration(start_date: str, end_date: str) -> int:
    """Calculate trip duration"""
    try:
        start = parser.parse(start_date).date()
        end = parser.parse(end_date).date()
        return (end - start).days + 1
    except:
        return 1

def get_budget_match_level(hotel: dict, budget_config: dict, nights: int) -> str:
    """Get budget match level description"""
    price = extract_price_value(hotel['price'])
    if price is None:
        return "Unknown"
    
    per_night_price = price / nights
    target_min = budget_config['hotel_budget_per_night']['min']
    target_max = budget_config['hotel_budget_per_night']['max']
    
    if target_min <= per_night_price <= target_max:
        return "Perfect Match"
    elif per_night_price < target_min:
        return "Below Budget"
    elif per_night_price <= target_max * 1.2:
        return "Slightly Above"
    else:
        return "Above Budget"

def calculate_hotel_budget_score(hotel: dict, budget_preference: str, nights: int) -> int:
    """Calculate budget appropriateness score for hotels"""
    budget_config = BUDGET_CONFIGS[budget_preference]
    target_min = budget_config['hotel_budget_per_night']['min']
    target_max = budget_config['hotel_budget_per_night']['max']
    
    price = extract_price_value(hotel['price'])
    if price is None:
        return None
    
    per_night_price = price / nights
    
    if target_min <= per_night_price <= target_max:
        return 1
    elif per_night_price < target_min:
        return 2 + int((target_min - per_night_price) / 10)
    else:
        return 3 + int((per_night_price - target_max) / 50)

def list_hotels_budget_aware(dest_id: str, checkin: str, checkout: str, adults: int = 1, 
                            budget_preference: str = "advance", limit: int = 30) -> list[dict]:
    """Budget-aware hotel search with filtering and scoring"""
    budget_config = BUDGET_CONFIGS[budget_preference]
    
    all_hotels = list_hotels(dest_id, checkin, checkout, adults, limit)
    
    if not all_hotels:
        return []
    
    nights = calculate_trip_duration(checkin, checkout) - 1
    nights = max(nights, 1)
    
    scored_hotels = []
    for hotel in all_hotels:
        score = calculate_hotel_budget_score(hotel, budget_preference, nights)
        if score is not None:
            hotel['budget_score'] = score
            hotel['budget_match'] = get_budget_match_level(hotel, budget_config, nights)
            scored_hotels.append(hotel)
    
    scored_hotels.sort(key=lambda x: x.get('budget_score', 999))
    
    min_budget = budget_config['hotel_budget_per_night']['min']
    max_budget = budget_config['hotel_budget_per_night']['max']
    
    filtered_hotels = filter_hotels_by_budget(scored_hotels, min_budget, max_budget, nights)
    
    if len(filtered_hotels) < 5 and len(scored_hotels) > len(filtered_hotels):
        expanded_min = min_budget * 0.5
        expanded_max = max_budget * 1.5
        filtered_hotels = filter_hotels_by_budget(scored_hotels, expanded_min, expanded_max, nights)
    
    return filtered_hotels

def filter_hotels_by_budget(hotels: list[dict], min_budget: float = 0, max_budget: float = 0, nights: int = 1) -> list[dict]:
    """Enhanced budget filtering with better price extraction"""
    if min_budget == 0 and max_budget == 0:
        return hotels
    
    filtered_hotels = []
    
    for hotel in hotels:
        total_price = extract_price_value(hotel['price'])
        
        if total_price is None:
            if min_budget == 0 and max_budget == 0:
                filtered_hotels.append(hotel)
            continue
        
        per_night_price = total_price / max(nights, 1)
        
        within_budget = True
        
        if min_budget > 0 and per_night_price < min_budget:
            within_budget = False
        
        if max_budget > 0 and per_night_price > max_budget:
            within_budget = False
        
        if within_budget:
            hotel_copy = hotel.copy()
            hotel_copy['per_night_price'] = f"${per_night_price:.0f}/night"
            filtered_hotels.append(hotel_copy)
    
    return filtered_hotels

def list_hotels(dest_id: str, checkin: str, checkout: str, adults: int = 1, limit: int = 30) -> list[dict]:
    """Enhanced hotel search with better error handling"""
    try:
        checkin_date = datetime.strptime(checkin, "%Y-%m-%d")
        checkout_date = datetime.strptime(checkout, "%Y-%m-%d")
        
        if checkout_date <= checkin_date:
            checkout_date = checkin_date + timedelta(days=1)
            checkout = checkout_date.strftime("%Y-%m-%d")
        
        url = f"https://{RAPIDAPI_HOST_HOTEL}/api/v1/hotels/searchHotels"
        
        params = {
            "dest_id": str(dest_id),
            "search_type": "city",
            "arrival_date": checkin,
            "departure_date": checkout,
            "adults_number": str(adults),
            "room_number": "1",
            "locale": "en-us",
            "currency": "USD",
            "order_by": "popularity"
        }
        
        time.sleep(1)
        
        resp = requests.get(url, headers=HEADERS_HOTEL, params=params, timeout=20)
        
        if resp.status_code == 429:
            time.sleep(30)
            resp = requests.get(url, headers=HEADERS_HOTEL, params=params, timeout=20)
        
        if resp.status_code == 200:
            try:
                data = resp.json()
                if data.get("status"):
                    data_obj = data.get("data", {})
                    hotel_results = data_obj.get("hotels", [])
                    
                    if hotel_results:
                        return parse_hotels_enhanced(hotel_results, limit)
                    
            except json.JSONDecodeError:
                pass
        
        return []
        
    except Exception:
        return []

def parse_hotels_enhanced(hotel_results: list, limit: int) -> list[dict]:
    """Enhanced hotel parsing"""
    hotels = []
    
    for hotel_data in hotel_results[:limit]:
        try:
            parsed_hotel = parse_from_accessibility_label(hotel_data)
            
            if not parsed_hotel:
                parsed_hotel = parse_from_property_object(hotel_data)
            
            if not parsed_hotel:
                parsed_hotel = parse_from_direct_fields(hotel_data)
            
            if parsed_hotel:
                hotels.append(parsed_hotel)
                
        except Exception:
            continue
    
    return hotels

def parse_from_accessibility_label(hotel_data: dict) -> dict:
    """Parse hotel info from accessibilityLabel"""
    try:
        accessibility_label = hotel_data.get('accessibilityLabel', '')
        if not accessibility_label:
            return None
        
        lines = accessibility_label.split('\n')
        if not lines:
            return None
        
        name = lines[0].strip() if lines else "Unknown Hotel"
        
        address = "Address not available"
        for line in lines[1:]:
            if 'km from centre' in line or 'from center' in line:
                address = line.strip()
                break
        
        price = "Price not available"
        price_patterns = [
            r'(\$?\d{1,4})\s*USD',
            r'USD\s*(\$?\d{1,4})',
            r'\$(\d{1,4})',
            r'(\d{1,4})\s*dollars?'
        ]
        
        for pattern in price_patterns:
            match = re.search(pattern, accessibility_label, re.IGNORECASE)
            if match:
                price_value = match.group(1).replace(',', '')
                price = f"${price_value} USD"
                break
        
        rating = "Not rated"
        rating_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:star|stars|out of)', accessibility_label, re.IGNORECASE)
        if rating_match:
            rating = f"{rating_match.group(1)} stars"
        
        return {
            "name": name,
            "address": address,
            "price": price,
            "rating": rating,
            "hotel_id": hotel_data.get("hotel_id", "N/A"),
            "source": "accessibility_label"
        }
        
    except Exception:
        return None

def parse_from_property_object(hotel_data: dict) -> dict:
    """Parse hotel info from property object"""
    try:
        property_obj = hotel_data.get('property', {})
        if not property_obj:
            return None
        
        name = property_obj.get('name', 'Unknown Hotel')
        
        address_parts = []
        if property_obj.get('address'):
            address_parts.append(property_obj['address'])
        if property_obj.get('city'):
            address_parts.append(property_obj['city'])
        
        address = ', '.join(address_parts) if address_parts else "Address not available"
        
        price = "Price not available"
        if 'price' in property_obj:
            price_obj = property_obj['price']
            if isinstance(price_obj, dict) and 'amount' in price_obj:
                currency = price_obj.get('currency', 'USD')
                price = f"${price_obj['amount']} {currency}"
            elif isinstance(price_obj, (int, float)):
                price = f"${price_obj} USD"
        
        rating = "Not rated"
        if 'rating' in property_obj:
            rating = f"{property_obj['rating']} stars"
        
        return {
            "name": name,
            "address": address,
            "price": price,
            "rating": rating,
            "hotel_id": hotel_data.get("hotel_id", property_obj.get("id", "N/A")),
            "source": "property_object"
        }
        
    except Exception:
        return None

def parse_from_direct_fields(hotel_data: dict) -> dict:
    """Parse hotel info from direct fields"""
    try:
        name_fields = ['name', 'hotel_name', 'title', 'property_name']
        name = "Unknown Hotel"
        for field in name_fields:
            if field in hotel_data and hotel_data[field]:
                name = str(hotel_data[field]).strip()
                break
        
        address_fields = ['address', 'location', 'area', 'district']
        address = "Address not available"
        for field in address_fields:
            if field in hotel_data and hotel_data[field]:
                address = str(hotel_data[field]).strip()
                break
        
        price_fields = ['price', 'rate', 'cost', 'amount']
        price = "Price not available"
        for field in price_fields:
            if field in hotel_data and hotel_data[field]:
                price_val = hotel_data[field]
                if isinstance(price_val, (int, float)):
                    price = f"${price_val} USD"
                elif isinstance(price_val, str) and any(c.isdigit() for c in price_val):
                    price = price_val
                break
        
        return {
            "name": name,
            "address": address,
            "price": price,
            "rating": "Not rated",
            "hotel_id": hotel_data.get("hotel_id", hotel_data.get("id", "N/A")),
            "source": "direct_fields"
        }
        
    except Exception:
        return None

def generate_budget_aware_packing_list(origin: str, destination: str, start_date: str, end_date: str, 
                                     party_type: str, num_people: int, budget_preference: str) -> dict:
    """Generate budget-appropriate packing list"""
    budget_config = BUDGET_CONFIGS[budget_preference]
    
    prompt = f"""
    Generate a comprehensive packing list for a {budget_preference.upper()} budget trip:
    
    Trip Details:
    - Origin: {origin}
    - Destination: {destination}
    - Start Date: {start_date}
    - End Date: {end_date}
    - Party Type: {party_type}
    - Number of People: {num_people}
    - Budget Level: {budget_preference.upper()}
    - Budget Description: {budget_config['description']}
    
    Consider the budget level when suggesting items:
    - BASIC: Focus on essentials, budget-friendly options, multipurpose items
    - ADVANCE: Include comfort items, quality basics, some extras
    - BUSINESS: Include luxury items, premium options, convenience items
    
    List 12-18 items appropriate for this budget level and destination.
    """
    
    response = llm.invoke(prompt)
    
    # Parse items
    lines = response.content.strip().split('\n')
    items = []
    for line in lines:
        line = line.strip()
        if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
            item = line.split('.', 1)[-1].strip() if '.' in line else line.strip('-• ')
            if item:
                items.append(item)
    
    return {"items": items}

def generate_budget_aware_itinerary(origin: str, destination: str, start_date: str, end_date: str, 
                                  party_type: str, num_people: int, budget_preference: str) -> dict:
    """Generate budget-appropriate itinerary"""
    budget_config = BUDGET_CONFIGS[budget_preference]
    
    prompt = f"""
    Create a detailed day-by-day itinerary for a {budget_preference.upper()} budget trip:
    
    Trip Details:
    - Origin: {origin}
    - Destination: {destination}
    - Start Date: {start_date}
    - End Date: {end_date}
    - Party Type: {party_type}
    - Number of People: {num_people}
    - Budget Level: {budget_preference.upper()}
    - Daily Food Budget: ${budget_config['daily_food_budget']}/person
    - Activity Budget Multiplier: {budget_config['activity_budget_multiplier']}x
    
    Tailor activities and recommendations based on budget level:
    - BASIC: Free attractions, budget restaurants, public transport, local experiences
    - ADVANCE: Mix of paid/free attractions, mid-range dining, some premium experiences
    - BUSINESS: Premium attractions, fine dining, luxury experiences, private transport
    
    Include specific restaurant/activity suggestions appropriate for the budget level.
    """
    
    response = llm.invoke(prompt)
    return {"itinerary": response.content}

def calculate_detailed_budget(origin: str, destination: str, start_date: str, end_date: str, 
                            party_type: str, num_people: int, budget_preference: str) -> dict:
    """Calculate detailed budget based on selected budget level"""
    duration = calculate_trip_duration(start_date, end_date)
    nights = max(duration - 1, 0)
    
    budget_config = BUDGET_CONFIGS[budget_preference]
    
    prompt = f"""
    Calculate a detailed {budget_preference.upper()} budget breakdown for:
    
    Trip Details:
    - Origin: {origin}
    - Destination: {destination}
    - Duration: {duration} days ({nights} nights)
    - Party Type: {party_type}
    - People: {num_people}
    - Budget Level: {budget_preference.upper()}
    
    Budget Configuration:
    - Flight Class: {budget_config['flight_class']}
    - Hotel Budget: ${budget_config['hotel_budget_per_night']['min']}-${budget_config['hotel_budget_per_night']['max']}/night
    - Daily Food Budget: ${budget_config['daily_food_budget']}/person
    - Activity Multiplier: {budget_config['activity_budget_multiplier']}x
    
    Calculate realistic costs for:
    1. Flights ({budget_config['flight_class']} class for {num_people} people)
    2. Accommodation ({nights} nights, {budget_config['hotel_star_min']}-{budget_config['hotel_star_max']} star hotels)
    3. Food (${budget_config['daily_food_budget']}/person/day for {duration} days)
    4. Activities (budget level: {budget_preference})
    5. Local Transport (budget level: {budget_preference})
    6. Miscellaneous (10-15% of total)
    
    Provide detailed breakdown with subtotals and grand total.
    Include budget level justification for each category.
    """
    
    response = llm.invoke(prompt)
    return {"budget_breakdown": response.content, "duration": duration}

def date_to_string(date_obj):
    """Convert date object to YYYY-MM-DD string"""
    if date_obj is None:
        return None
    return date_obj.strftime("%Y-%m-%d")

# Streamlit UI
def main():
    initialize_session_state()
    
    # Header
    st.title("🌍 AI-Powered Budget-Aware Travel Planning System")
    st.markdown("---")
    
    # Progress Navigator
    steps = [
        "1️⃣ Input Travel Details",
        "2️⃣ Complete Information", 
        "3️⃣ Create Travel Plan",
        "4️⃣ Search & Results ✅"
    ]
    
    # Sidebar
    with st.sidebar:
        st.header("🎯 Travel Preferences")
        
        # Budget Level Quick Selector
        budget_options = ["basic", "advance", "business"]
        budget_labels = {
            "basic": "💰 Basic - Budget-friendly essentials",
            "advance": "⭐ Advance - Mid-range comfort", 
            "business": "✨ Business - Premium luxury"
        }
        
        selected_budget = st.selectbox(
            "Budget Level",
            budget_options,
            format_func=lambda x: budget_labels[x],
            index=1,
            key="sidebar_budget"
        )
        
        # Show budget details
        budget_config = BUDGET_CONFIGS[selected_budget]
        st.info(f"""
        **{selected_budget.upper()} Budget Details:**
        - ✈️ Flight: {budget_config['flight_class']}
        - 🏨 Hotel: ${budget_config['hotel_budget_per_night']['min']}-${budget_config['hotel_budget_per_night']['max']}/night
        - 🍽️ Food: ${budget_config['daily_food_budget']}/person/day
        - 📝 {budget_config['description']}
        """)
        
        # Progress indicator
        st.markdown("### 📊 Progress")
        current_step = st.session_state.step
        for i, step in enumerate(steps):
            if i <= current_step:
                st.success(step)
            else:
                st.info(step)
        
        # Developer Mode Toggle
        dev_mode = st.toggle("🔧 Developer Mode", help="Simulate results if API keys are missing")
    
    # Main Content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Trip Description Input
        st.header("🎯 Describe Your Travel Plans")
        
        trip_description = st.text_area(
            "Enter your travel details (destination, dates, companions, preferences):",
            placeholder="Example: I want to fly from Tokyo to Paris with my daughter, 2 adults as well from 2025-10-10 to 2025-10-15",
            height=120,
            key="trip_description"
        )
        
        # Budget Level Selector (linked to sidebar)
        detected_budget = detect_budget_from_input(trip_description) if trip_description else None
        
        if detected_budget:
            st.info(f"💡 Detected budget preference: **{detected_budget.upper()}**")
            budget_preference = st.selectbox(
                "Confirm Budget Level:",
                budget_options,
                index=budget_options.index(detected_budget),
                format_func=lambda x: budget_labels[x],
                key="main_budget"
            )
        else:
            budget_preference = st.selectbox(
                "Select Budget Level:",
                budget_options,
                index=budget_options.index(selected_budget),
                format_func=lambda x: budget_labels[x],
                key="main_budget_fallback"
            )
        
        # Sync with sidebar
        if budget_preference != st.session_state.get("sidebar_budget"):
            st.session_state.sidebar_budget = budget_preference
        
        # Plan Trip Button
        plan_trip = st.button("🚀 Plan Trip", type="primary", use_container_width=True)
        
        # Fallback Form (shown if LLM parsing fails or user requests)
        show_manual_form = st.checkbox("📝 Use Manual Input Form", help="Fill in details manually instead of using AI parsing")
        
        if show_manual_form or (st.session_state.get('show_fallback_form', False)):
            st.markdown("### ✏️ Manual Trip Details")
            
            col_a, col_b = st.columns(2)
            with col_a:
                manual_origin = st.text_input("From City:", key="manual_origin")
                manual_departure = st.date_input("Departure Date:", key="manual_departure")
                manual_adults = st.number_input("Adults:", min_value=1, max_value=10, value=2, key="manual_adults")
            
            with col_b:
                manual_destination = st.text_input("To City:", key="manual_destination")
                manual_return = st.date_input("Return Date (optional):", key="manual_return", value=None)
                manual_children = st.number_input("Children:", min_value=0, max_value=10, value=0, key="manual_children")
            
            manual_party_type = st.selectbox("Party Type:", ["solo", "family", "friends"], key="manual_party")
    
    with col2:
        # Budget Configuration Display
        st.header("💰 Budget Configuration")
        
        config = BUDGET_CONFIGS[budget_preference]
        
        st.markdown(f"""
        **{budget_preference.upper()} Level**
        
        ✈️ **Flight Class:** {config['flight_class']}
        
        🏨 **Hotel Budget:** ${config['hotel_budget_per_night']['min']}-${config['hotel_budget_per_night']['max']}/night
        
        ⭐ **Hotel Stars:** {config['hotel_star_min']}-{config['hotel_star_max']} stars
        
        🍽️ **Daily Food:** ${config['daily_food_budget']}/person
        
        🎭 **Activity Budget:** {int(config['activity_budget_multiplier']*100)}% of standard
        
        📝 **Description:** {config['description']}
        """)
    
    # Process Trip Planning
    if plan_trip and (trip_description or show_manual_form):
        st.session_state.step = 1
        
        with st.spinner("🤖 Processing your travel request..."):
            # Parse or use manual input
            if show_manual_form and not trip_description:
                # Create travel plan from manual input
                travel_plan = TravelPlan(
                    origin_city=st.session_state.manual_origin,
                    destination_city=st.session_state.manual_destination,
                    departure_date=date_to_string(st.session_state.manual_departure),
                    return_date=date_to_string(st.session_state.manual_return) if st.session_state.manual_return else None,
                    adults=st.session_state.manual_adults,
                    children=st.session_state.manual_children,
                    party_type=st.session_state.manual_party,
                    budget_preference=budget_preference,
                    cabin_class=config['flight_class'],
                    hotel_budget_min=config['hotel_budget_per_night']['min'],
                    hotel_budget_max=config['hotel_budget_per_night']['max']
                )
            else:
                # Use LLM to parse
                travel_plan = main_llm_coordinator(trip_description, budget_preference)
                
                if travel_plan is None:
                    st.error("❌ Failed to parse travel details. Please use the manual form.")
                    st.session_state.show_fallback_form = True
                    st.rerun()
            
            if travel_plan:
                st.session_state.travel_plan = travel_plan
                st.session_state.step = 2
        
        # Display Parsed Plan
        if st.session_state.travel_plan:
            plan = st.session_state.travel_plan
            
            st.success("✅ Travel plan parsed successfully!")
            
            # Plan Summary Card
            with st.container():
                st.markdown("### 📋 Parsed Travel Plan")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("From", plan.origin_city)
                    st.metric("To", plan.destination_city)
                
                with col2:
                    st.metric("Departure", plan.departure_date)
                    st.metric("Return", plan.return_date or "One-way")
                
                with col3:
                    st.metric("Travelers", f"{plan.adults} adults, {plan.children} children")
                    st.metric("Party Type", plan.party_type.title())
                
                st.info(f"""
                🎯 **Budget Level:** {plan.budget_preference.upper()}
                ✈️ **Flight Class:** {plan.cabin_class}
                🏨 **Hotel Budget:** ${plan.hotel_budget_min}-${plan.hotel_budget_max}/night
                📝 **{config['description']}**
                """)
            
            st.session_state.step = 3
            
            # Flight Search
            with st.spinner(f"✈️ SEARCHING {plan.budget_preference.upper()} BUDGET FLIGHTS..."):
                try:
                    origin_airport = llm_get_airport_code(plan.origin_city)
                    dest_airport = llm_get_airport_code(plan.destination_city)
                    
                    st.session_state.airport_codes = {
                        'origin': origin_airport,
                        'destination': dest_airport
                    }
                    
                    st.info(f"""
                    🛫 **{origin_airport['code']}** - {origin_airport['airport_name']}
                    
                    🛬 **{dest_airport['code']}** - {dest_airport['airport_name']}
                    """)
                    
                    if not dev_mode:
                        flights = search_flights_budget_aware(
                            origin_airport['code'],
                            dest_airport['code'],
                            plan.departure_date,
                            plan.budget_preference,
                            plan.adults,
                            plan.children
                        )
                        st.session_state.flights = flights
                    else:
                        # Developer mode - simulate flight data
                        st.session_state.flights = [
                            {
                                "departure_time": "08:30",
                                "from_code": origin_airport['code'],
                                "to_code": dest_airport['code'],
                                "carrier": "Demo Airlines",
                                "searched_cabin": "ECONOMY",
                                "duration_minutes": 480,
                                "is_direct": True,
                                "stops": 0,
                                "price": "650",
                                "budget_score": 1
                            }
                        ]
                
                except Exception as e:
                    st.error(f"❌ Flight search error: {e}")
                    st.session_state.flights = []
            
            # Display Flights
            if st.session_state.flights:
                st.markdown("### ✈️ Flight Results")
                
                flights_data = []
                for flight in st.session_state.flights[:10]:
                    dep_time = flight["departure_time"][11:16] if len(flight["departure_time"]) > 10 else flight["departure_time"][:5]
                    route = f"{flight['from_code']}→{flight['to_code']}"
                    duration = f"{flight['duration_minutes']}m" if flight['duration_minutes'] > 0 else "N/A"
                    stops = "Direct" if flight["is_direct"] else f"{flight['stops']} stop"
                    price = f"${flight['price']}" if flight['price'] != "N/A" else "N/A"
                    cabin = flight.get('searched_cabin', flight.get('cabin_class', 'ECONOMY'))
                    budget_match = "Perfect" if flight.get('budget_score', 5) <= 2 else "Good" if flight.get('budget_score', 5) <= 3 else "OK"
                    
                    flights_data.append({
                        "Time": dep_time,
                        "Route": route,
                        "Carrier": flight['carrier'][:20],
                        "Class": cabin,
                        "Duration": duration,
                        "Stops": stops,
                        "Price": price,
                        "Match": budget_match
                    })
                
                df_flights = pd.DataFrame(flights_data)
                st.dataframe(df_flights, use_container_width=True, hide_index=True)
                
                st.success(f"✅ Found {len(st.session_state.flights)} flights matching {plan.budget_preference.upper()} budget")
            else:
                st.warning("❌ No flights found. Try adjusting your budget level, dates, or destination.")
            
            # Hotel Search
            with st.spinner(f"🏨 SEARCHING {plan.budget_preference.upper()} BUDGET HOTELS..."):
                try:
                    dest_id = search_destination(plan.destination_city)
                    
                    if dest_id:
                        checkout_date = plan.return_date
                        if not checkout_date:
                            checkout_date = (datetime.strptime(plan.departure_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
                        
                        if not dev_mode:
                            hotels = list_hotels_budget_aware(
                                dest_id,
                                plan.departure_date,
                                checkout_date,
                                plan.adults,
                                plan.budget_preference,
                                limit=30
                            )
                            st.session_state.hotels = hotels
                        else:
                            # Developer mode - simulate hotel data
                            st.session_state.hotels = [
                                {
                                    "name": "Demo Hotel Paris",
                                    "address": "123 Demo Street, Paris",
                                    "price": "$180 USD",
                                    "per_night_price": "$180/night",
                                    "rating": "4 stars",
                                    "hotel_id": "demo123",
                                    "source": "demo",
                                    "budget_match": "Perfect Match",
                                    "budget_score": 1
                                }
                            ]
                    else:
                        st.session_state.hotels = []
                        
                except Exception as e:
                    st.error(f"❌ Hotel search error: {e}")
                    st.session_state.hotels = []
            
            # Display Hotels
            if st.session_state.hotels:
                st.markdown("### 🏨 Hotel Results")
                
                st.info(f"""
                🎯 **Budget Range:** ${config['hotel_budget_per_night']['min']}-${config['hotel_budget_per_night']['max']}/night
                
                ⭐ **Target Stars:** {config['hotel_star_min']}-{config['hotel_star_max']} stars
                """)
                
                for i, hotel in enumerate(st.session_state.hotels[:10], 1):
                    with st.container():
                        col1, col2 = st.columns([3, 1])
                        
                        with col1:
                            st.markdown(f"**{i}. {hotel['name']}**")
                            st.text(f"📍 {hotel['address']}")
                            
                            price_info = f"💰 {hotel['price']}"
                            if 'per_night_price' in hotel:
                                price_info += f" • 🌙 {hotel['per_night_price']}"
                            st.text(price_info)
                            
                            if hotel.get('rating', 'Not rated') != 'Not rated':
                                st.text(f"⭐ {hotel['rating']}")
                        
                        with col2:
                            budget_match = hotel.get('budget_match', 'Unknown')
                            if budget_match == "Perfect Match":
                                st.success(f"🎯 {budget_match}")
                            elif budget_match == "Below Budget":
                                st.info(f"💰 {budget_match}")
                            elif budget_match == "Slightly Above":
                                st.warning(f"📈 {budget_match}")
                            else:
                                st.error(f"💸 {budget_match}")
                        
                        st.markdown("---")
                
                # Budget Analysis
                st.markdown("#### 🏷️ Budget Analysis")
                
                budget_categories = {
                    "Perfect Match": [],
                    "Below Budget": [],
                    "Slightly Above": [],
                    "Above Budget": []
                }
                
                for hotel in st.session_state.hotels:
                    match_level = hotel.get('budget_match', 'Unknown')
                    if match_level in budget_categories:
                        budget_categories[match_level].append(hotel)
                
                analysis_cols = st.columns(4)
                
                for i, (category, hotel_list) in enumerate(budget_categories.items()):
                    with analysis_cols[i]:
                        if hotel_list:
                            st.metric(category, len(hotel_list))
                            for hotel in hotel_list[:3]:
                                per_night = hotel.get('per_night_price', hotel['price'])
                                st.caption(f"• {hotel['name'][:25]}...")
                        else:
                            st.metric(category, 0)
                
                st.success(f"✅ Found {len(st.session_state.hotels)} hotels matching {plan.budget_preference.upper()} budget")
            else:
                st.warning("❌ No hotels found matching budget criteria. Try adjusting your budget level, dates, or destination.")
            
            st.session_state.step = 4
            
            # Generated Content
            with st.spinner(f"📝 GENERATING {plan.budget_preference.upper()} BUDGET TRAVEL PLAN..."):
                try:
                    # Generate packing list
                    packing_result = generate_budget_aware_packing_list(
                        plan.origin_city,
                        plan.destination_city,
                        plan.departure_date,
                        plan.return_date or plan.departure_date,
                        plan.party_type,
                        plan.adults + plan.children,
                        plan.budget_preference
                    )
                    st.session_state.packing_list = packing_result
                    
                    # Generate itinerary
                    itinerary_result = generate_budget_aware_itinerary(
                        plan.origin_city,
                        plan.destination_city,
                        plan.departure_date,
                        plan.return_date or plan.departure_date,
                        plan.party_type,
                        plan.adults + plan.children,
                        plan.budget_preference
                    )
                    st.session_state.itinerary = itinerary_result
                    
                    # Generate budget breakdown
                    budget_result = calculate_detailed_budget(
                        plan.origin_city,
                        plan.destination_city,
                        plan.departure_date,
                        plan.return_date or plan.departure_date,
                        plan.party_type,
                        plan.adults + plan.children,
                        plan.budget_preference
                    )
                    st.session_state.budget_breakdown = budget_result
                    
                except Exception as e:
                    st.error(f"❌ Content generation error: {e}")
            
            # Display Generated Content
            if st.session_state.packing_list:
                st.markdown(f"### 🧳 {plan.budget_preference.upper()} Budget Packing List")
                
                for i, item in enumerate(st.session_state.packing_list["items"], 1):
                    st.markdown(f"{i:2d}. {item}")
            
            if st.session_state.itinerary:
                st.markdown(f"### 🗓️ {plan.budget_preference.upper()} Budget Itinerary")
                
                st.markdown(st.session_state.itinerary["itinerary"])
            
            if st.session_state.budget_breakdown:
                st.markdown(f"### 💰 Detailed {plan.budget_preference.upper()} Budget Breakdown")
                
                st.markdown(st.session_state.budget_breakdown["budget_breakdown"])
            
            # Export Options
            st.markdown("### 📥 Export Options")
            
            export_cols = st.columns(3)
            
            with export_cols[0]:
                if st.session_state.packing_list:
                    packing_text = f"# {plan.budget_preference.upper()} Budget Packing List\n\n"
                    for i, item in enumerate(st.session_state.packing_list["items"], 1):
                        packing_text += f"{i}. {item}\n"
                    
                    st.download_button(
                        "📄 Download Packing List",
                        packing_text,
                        f"packing_list_{plan.budget_preference}.txt",
                        "text/plain"
                    )
            
            with export_cols[1]:
                if st.session_state.itinerary:
                    itinerary_text = f"# {plan.budget_preference.upper()} Budget Itinerary\n\n{st.session_state.itinerary['itinerary']}"
                    
                    st.download_button(
                        "📅 Download Itinerary",
                        itinerary_text,
                        f"itinerary_{plan.budget_preference}.md",
                        "text/markdown"
                    )
            
            with export_cols[2]:
                if st.session_state.budget_breakdown:
                    budget_text = f"# {plan.budget_preference.upper()} Budget Breakdown\n\n{st.session_state.budget_breakdown['budget_breakdown']}"
                    
                    st.download_button(
                        "💰 Download Budget",
                        budget_text,
                        f"budget_{plan.budget_preference}.txt",
                        "text/plain"
                    )
            
            # Success Message
            st.success(f"🎉 Budget-aware travel planning complete! Have a great {plan.budget_preference} trip!")
    
    elif plan_trip and not trip_description and not show_manual_form:
        st.error("❌ Please provide travel details or use the manual form.")

if __name__ == "__main__":
    main()