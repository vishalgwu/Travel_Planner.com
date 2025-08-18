import os
import requests
import json
import time
import re
from datetime import datetime, timedelta
from dotenv import load_dotenv
from openai import OpenAI
from dateutil import parser
from langchain_openai import ChatOpenAI
from typing import Annotated, Literal, Sequence, TypedDict
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages

# Load environment variables
load_dotenv()

# Initialize all required APIs
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)

# API Keys and Headers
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

# ==================== BUDGET CONFIGURATION ====================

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
        "flight_class": "ECONOMY",  # Can upgrade to Premium Economy if available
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

# ==================== ENHANCED LLM COORDINATOR ====================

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

def get_budget_clarification() -> str:
    """Interactive budget preference selection"""
    print("\n💰 BUDGET PREFERENCE SELECTION")
    print("=" * 50)
    print("Please choose your travel budget level:")
    print()
    
    for level, config in BUDGET_CONFIGS.items():
        hotel_range = f"${config['hotel_budget_per_night']['min']}-{config['hotel_budget_per_night']['max']}/night"
        print(f"🎯 {level.upper()}")
        print(f"   ✈️  Flight Class: {config['flight_class']}")
        print(f"   🏨 Hotel Range: {hotel_range} ({config['hotel_star_min']}-{config['hotel_star_max']} stars)")
        print(f"   🍽️  Daily Food: ${config['daily_food_budget']}/person")
        print(f"   📝 {config['description']}")
        print()
    
    while True:
        choice = input("Enter your choice (basic/advance/business): ").lower().strip()
        if choice in BUDGET_CONFIGS:
            return choice
        print("❌ Invalid choice. Please enter: basic, advance, or business")

def detect_travel_companions(user_input: str) -> dict:
    """Enhanced function to detect travel companions and party details"""
    user_lower = user_input.lower()
    
    # Keywords that indicate travel companions
    companion_indicators = {
        'family': ['family', 'parents', 'mom', 'dad', 'mother', 'father', 'kids', 'children', 'son', 'daughter', 'spouse', 'husband', 'wife'],
        'friends': ['friends', 'buddy', 'buddies', 'mates', 'group'],
        'romantic': ['girlfriend', 'boyfriend', 'partner', 'fiancé', 'fiancée'],
        'siblings': ['sister', 'brother', 'sibling'],
        'colleagues': ['colleague', 'coworker', 'team', 'office']
    }
    
    # Number extraction patterns
    number_patterns = [
        r'\b(\d+)\s*(?:people|persons|travelers|adults|members)\b',
        r'\bwe\s+(\d+)\b',
        r'\b(\d+)\s+of\s+us\b',
        r'\bgroup\s+of\s+(\d+)\b'
    ]
    
    detected_companions = []
    party_type = "solo"  # default
    total_people = 1  # default to 1 (the user)
    
    # Check for companion indicators
    for category, keywords in companion_indicators.items():
        for keyword in keywords:
            if keyword in user_lower:
                detected_companions.append((category, keyword))
    
    # Extract numbers
    for pattern in number_patterns:
        matches = re.findall(pattern, user_lower, re.IGNORECASE)
        if matches:
            total_people = int(matches[0])
            break
    
    # Determine party type based on detected companions
    if detected_companions:
        companion_types = [comp[0] for comp in detected_companions]
        
        if 'family' in companion_types or 'romantic' in companion_types:
            party_type = "family"
        elif 'friends' in companion_types or 'colleagues' in companion_types:
            party_type = "friends"
        elif 'siblings' in companion_types:
            party_type = "family"  # Siblings are family
    
    # If we found specific companions mentioned, increase people count
    if detected_companions and total_people == 1:
        # User mentioned companions but no specific number, assume at least 2
        total_people = 2
    
    # Handle special cases in text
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

def main_llm_coordinator(user_input: str) -> TravelPlan:
    """Enhanced LLM coordinator with budget-aware parsing and better companion detection"""
    
    # Detect travel companions first
    companion_info = detect_travel_companions(user_input)
    
    # First, let user clarify budget if not clear from input
    budget_keywords = {
        "basic": ["budget", "cheap", "economy", "basic", "affordable", "low cost"],
        "advance": ["mid-range", "advance", "medium", "standard", "comfortable", "moderate"],
        "business": ["business", "luxury", "premium", "first class", "high-end", "expensive"]
    }
    
    detected_budget = None
    user_lower = user_input.lower()
    
    for budget_type, keywords in budget_keywords.items():
        if any(keyword in user_lower for keyword in keywords):
            detected_budget = budget_type
            break
    
    if not detected_budget:
        print("🤔 Budget preference not clearly specified in your request.")
        detected_budget = get_budget_clarification()
    else:
        print(f"💡 Detected budget preference: {detected_budget.upper()}")
        confirm = input(f"Is '{detected_budget}' correct? (y/n): ").lower().strip()
        if confirm.startswith('n'):
            detected_budget = get_budget_clarification()
    
    # Get budget configuration
    budget_config = BUDGET_CONFIGS[detected_budget]
    
    # Display detected companion info
    if companion_info['detected_companions']:
        companions_text = ', '.join([comp[1] for comp in companion_info['detected_companions']])
        print(f"👥 Detected travel companions: {companions_text}")
        print(f"🎭 Detected party type: {companion_info['party_type']}")
        print(f"👨‍👩‍👧‍👦 Estimated total travelers: {companion_info['total_people']}")
    
    prompt = f"""
    You are an expert travel planning coordinator. Parse the user's travel request and extract comprehensive travel information.
    
    User input: "{user_input}"
    Selected Budget Level: {detected_budget}
    Budget Configuration: {budget_config}
    
    Companion Analysis:
    - Detected companions: {companion_info['detected_companions']}
    - Suggested party type: {companion_info['party_type']}
    - Suggested total people: {companion_info['total_people']}
    
    Extract and fill in the following information. Use the budget configuration and companion analysis to set appropriate defaults:
    
    Please respond with ONLY valid JSON in this exact format:
    {{
        "origin_city": "<departure city>",
        "destination_city": "<destination city>", 
        "departure_date": "<YYYY-MM-DD format>",
        "return_date": "<YYYY-MM-DD format or null for one-way>",
        "adults": <number of adults based on companion analysis>,
        "children": <number of children>,
        "party_type": "<solo|family|friends based on companion analysis>",
        "budget_preference": "{detected_budget}",
        "cabin_class": "{budget_config['flight_class']}",
        "hotel_budget_min": {budget_config['hotel_budget_per_night']['min']},
        "hotel_budget_max": {budget_config['hotel_budget_per_night']['max']}
    }}
    
    Rules:
    - If dates are relative (like "next week", "tomorrow"), convert to actual YYYY-MM-DD format
    - If return date not specified, set to null (not as string "null", but actual null)
    - Use the companion analysis to determine adults count and party_type
    - If companion analysis suggests specific values, use those
    - Use the selected budget level and its configuration for cabin_class and hotel budgets
    - Handle common typos like "mew york" -> "new york"
    - Current date for reference: {datetime.now().strftime('%Y-%m-%d')}
    
    IMPORTANT: return_date should be actual null (not string) if one-way trip.
    """
    
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    
    try:
        data = json.loads(response.choices[0].message.content)
        print(f"✅ LLM successfully parsed travel requirements")
        return TravelPlan(**data)
    except (json.JSONDecodeError, Exception) as e:
        print(f"⚠️ LLM parsing failed, using interactive input: {e}")
        return get_interactive_plan(user_input, detected_budget, companion_info)

def get_interactive_plan(user_input: str, budget_preference: str, companion_info: dict) -> TravelPlan:
    """Enhanced interactive input collection with budget awareness and companion detection"""
    print("\n📝 Let's gather your travel details step by step...")
    
    budget_config = BUDGET_CONFIGS[budget_preference]
    
    # Try to extract basic info from user input with better parsing
    words = user_input.lower().split()
    
    # Smart defaults based on user input
    default_origin = ""
    default_dest = ""
    default_date = ""
    default_adults = companion_info['total_people']  # Use detected total
    default_party = companion_info['party_type']  # Use detected party type
    
    # Better city extraction with typo handling
    if "from" in words:
        from_idx = words.index("from")
        if from_idx + 1 < len(words):
            potential_origin = " ".join(words[from_idx+1:from_idx+3]).replace("to", "").strip()
            # Handle common typos
            if "mew york" in potential_origin:
                potential_origin = "new york"
            default_origin = potential_origin
    
    if "to" in words:
        to_idx = words.index("to")
        if to_idx + 1 < len(words):
            default_dest = " ".join(words[to_idx+1:to_idx+3]).strip()
    
    # Extract date patterns
    import re
    date_pattern = r'\d{4}-\d{2}-\d{2}'
    dates = re.findall(date_pattern, user_input)
    if dates:
        default_date = dates[0]
    
    # Collect missing information
    origin = input(f"From which city? {f'[{default_origin}]: ' if default_origin else ''}")
    origin = origin.strip() or default_origin or "New York"
    
    dest = input(f"To which city? {f'[{default_dest}]: ' if default_dest else ''}")
    dest = dest.strip() or default_dest or "Tokyo"
    
    dep_date = input(f"Departure date (YYYY-MM-DD)? {f'[{default_date}]: ' if default_date else ''}")
    dep_date = dep_date.strip() or default_date or (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d")
    
    ret_date_input = input("Return date (YYYY-MM-DD) or press Enter for one-way: ").strip()
    ret_date = ret_date_input if ret_date_input else None
    
    # Enhanced companion questioning logic
    if companion_info['needs_clarification']:
        # Only ask if we couldn't detect companions from the input
        adults_input = input(f"Number of adults? [{default_adults}]: ")
        adults = int(adults_input) if adults_input.strip() else default_adults
        
        children_input = input("Number of children? [0]: ")
        children = int(children_input) if children_input.strip() else 0
        
        # Only ask party type if not already determined
        if default_party == "solo" and adults > 1:
            party_input = input("Travel type (solo/family/friends)? [friends]: ")
            party = party_input.strip() or "friends"
        else:
            party_input = input(f"Travel type (solo/family/friends)? [{default_party}]: ")
            party = party_input.strip() or default_party
    else:
        # Use detected values but allow override
        print(f"👥 Based on your input, detected: {default_adults} adults, party type: {default_party}")
        confirm = input("Is this correct? (y/n): ").lower().strip()
        
        if confirm.startswith('n'):
            adults_input = input(f"Number of adults? [{default_adults}]: ")
            adults = int(adults_input) if adults_input.strip() else default_adults
            
            children_input = input("Number of children? [0]: ")
            children = int(children_input) if children_input.strip() else 0
            
            party_input = input(f"Travel type (solo/family/friends)? [{default_party}]: ")
            party = party_input.strip() or default_party
        else:
            adults = default_adults
            children = 0  # Default to no children unless specified
            party = default_party
    
    return TravelPlan(
        origin_city=origin,
        destination_city=dest,
        departure_date=dep_date,
        return_date=ret_date,  # Now properly handles None
        adults=adults,
        children=children,
        party_type=party,
        budget_preference=budget_preference,
        cabin_class=budget_config['flight_class'],
        hotel_budget_min=budget_config['hotel_budget_per_night']['min'],
        hotel_budget_max=budget_config['hotel_budget_per_night']['max']
    )

# ==================== BUDGET-AWARE FLIGHT SEARCH ====================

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
    
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    
    try:
        return json.loads(response.choices[0].message.content)
    except:
        return {"code": "UNK", "airport_name": "Unknown", "city": city_name, "country": "Unknown"}

def search_flights_budget_aware(origin_code: str, dest_code: str, depart_date: str, 
                               budget_preference: str, adults: int = 1, children: int = 0) -> list[dict]:
    """Budget-aware flight search that tries multiple cabin classes based on budget"""
    
    budget_config = BUDGET_CONFIGS[budget_preference]
    primary_cabin = budget_config['flight_class']
    
    # Define cabin class priority based on budget
    cabin_priority = {
        "basic": ["ECONOMY"],
        "advance": ["ECONOMY", "PREMIUM_ECONOMY"],
        "business": ["BUSINESS", "FIRST", "PREMIUM_ECONOMY"]
    }
    
    all_flights = []
    
    for cabin_class in cabin_priority[budget_preference]:
        print(f"🔍 Searching {cabin_class} class flights...")
        flights = search_flights(origin_code, dest_code, depart_date, cabin_class, adults, children)
        
        # Tag flights with cabin class for sorting
        for flight in flights:
            flight['searched_cabin'] = cabin_class
            flight['budget_score'] = calculate_flight_budget_score(flight, budget_preference)
        
        all_flights.extend(flights)
        
        # For basic budget, only search economy
        if budget_preference == "basic":
            break
    
    # Sort flights by budget score and price
    all_flights.sort(key=lambda x: (x.get('budget_score', 0), 
                                   float(x.get('price', 999999)) if x.get('price') != 'N/A' else 999999))
    
    return all_flights

def calculate_flight_budget_score(flight: dict, budget_preference: str) -> int:
    """Calculate a budget appropriateness score for flights (lower is better)"""
    cabin_scores = {
        "ECONOMY": {"basic": 1, "advance": 2, "business": 3},
        "PREMIUM_ECONOMY": {"basic": 4, "advance": 1, "business": 2},
        "BUSINESS": {"basic": 5, "advance": 4, "business": 1},
        "FIRST": {"basic": 6, "advance": 5, "business": 1}
    }
    
    cabin = flight.get('searched_cabin', 'ECONOMY')
    return cabin_scores.get(cabin, {}).get(budget_preference, 5)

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
        
        time.sleep(2)  # Rate limiting
        
        resp = requests.get(url, headers=HEADERS_FLIGHT, params=params, timeout=30)
        
        if resp.status_code == 429:
            print("⏳ Rate limit, waiting...")
            time.sleep(10)
            resp = requests.get(url, headers=HEADERS_FLIGHT, params=params, timeout=30)
        
        resp.raise_for_status()
        response_data = resp.json()
        
        return parse_flight_response(response_data)
        
    except Exception as e:
        print(f"❌ Flight search error: {e}")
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
            
        except Exception as e:
            continue
    
    return flights

# ==================== BUDGET-AWARE HOTEL SEARCH ====================

def search_destination(query: str, auto_select: bool = True) -> str:
    """Enhanced destination search with better error handling"""
    try:
        url = f"https://{RAPIDAPI_HOST_HOTEL}/api/v1/hotels/searchDestination"
        params = {"query": query}
        
        print(f"🔍 Searching destinations for: '{query}'")
        
        resp = requests.get(url, headers=HEADERS_HOTEL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        
        print(f"🔍 API Response Status: {data.get('status')}")
        
        if not data.get("status"):
            error_msg = data.get('message', 'Unknown API error')
            print(f"❌ API returned error: {error_msg}")
            return None
        
        results = data.get("data", [])
        if not results:
            raise ValueError(f"No destinations found for '{query}'")
        
        print(f"✅ Found {len(results)} destinations")
        selected = results[0]
        print(f"✅ Selected: {selected['name']} (ID: {selected['dest_id']})")
        return selected["dest_id"]
        
    except Exception as e:
        print(f"❌ Destination search failed: {e}")
        return None

def list_hotels_budget_aware(dest_id: str, checkin: str, checkout: str, adults: int = 1, 
                            budget_preference: str = "advance", limit: int = 30) -> list[dict]:
    """Budget-aware hotel search with filtering and scoring"""
    
    budget_config = BUDGET_CONFIGS[budget_preference]
    
    print(f"🏨 Searching hotels for {budget_preference.upper()} budget:")
    print(f"   💰 Target range: ${budget_config['hotel_budget_per_night']['min']}-${budget_config['hotel_budget_per_night']['max']}/night")
    print(f"   ⭐ Target stars: {budget_config['hotel_star_min']}-{budget_config['hotel_star_max']} stars")
    
    # Get all hotels first
    all_hotels = list_hotels(dest_id, checkin, checkout, adults, limit)
    
    if not all_hotels:
        return []
    
    # Calculate nights for budget filtering
    nights = calculate_trip_duration(checkin, checkout) - 1
    nights = max(nights, 1)
    
    # Score and filter hotels based on budget
    scored_hotels = []
    for hotel in all_hotels:
        score = calculate_hotel_budget_score(hotel, budget_preference, nights)
        if score is not None:  # Only include hotels we can score
            hotel['budget_score'] = score
            hotel['budget_match'] = get_budget_match_level(hotel, budget_config, nights)
            scored_hotels.append(hotel)
    
    # Sort by budget score (lower is better match)
    scored_hotels.sort(key=lambda x: x.get('budget_score', 999))
    
    # Apply budget filtering
    min_budget = budget_config['hotel_budget_per_night']['min']
    max_budget = budget_config['hotel_budget_per_night']['max']
    
    filtered_hotels = filter_hotels_by_budget(scored_hotels, min_budget, max_budget, nights)
    
    # If strict filtering returns too few results, include near-matches
    if len(filtered_hotels) < 5 and len(scored_hotels) > len(filtered_hotels):
        print(f"🔄 Expanding search to include near-budget matches...")
        # Include hotels within 50% of budget range
        expanded_min = min_budget * 0.5
        expanded_max = max_budget * 1.5
        filtered_hotels = filter_hotels_by_budget(scored_hotels, expanded_min, expanded_max, nights)
    
    return filtered_hotels

def calculate_hotel_budget_score(hotel: dict, budget_preference: str, nights: int) -> int:
    """Calculate budget appropriateness score for hotels (lower is better)"""
    budget_config = BUDGET_CONFIGS[budget_preference]
    target_min = budget_config['hotel_budget_per_night']['min']
    target_max = budget_config['hotel_budget_per_night']['max']
    
    price = extract_price_value(hotel['price'])
    if price is None:
        return None
    
    per_night_price = price / nights
    
    # Score based on how well it fits the budget range
    if target_min <= per_night_price <= target_max:
        return 1  # Perfect match
    elif per_night_price < target_min:
        return 2 + int((target_min - per_night_price) / 10)  # Below budget
    else:
        return 3 + int((per_night_price - target_max) / 50)  # Above budget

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

def calculate_trip_duration(start_date: str, end_date: str) -> int:
    """Calculate trip duration"""
    try:
        start = parser.parse(start_date).date()
        end = parser.parse(end_date).date()
        return (end - start).days + 1
    except:
        return 1

def extract_price_value(price_str: str) -> float:
    """Extract numeric price value from price string"""
    if not price_str or price_str == "Price not available":
        return None
    
    price_match = re.search(r'(\d+(?:\.\d+)?)', price_str.replace(',', ''))
    if price_match:
        return float(price_match.group(1))
    return None

def filter_hotels_by_budget(hotels: list[dict], min_budget: float = 0, max_budget: float = 0, nights: int = 1) -> list[dict]:
    """Enhanced budget filtering with better price extraction"""
    if min_budget == 0 and max_budget == 0:
        return hotels
    
    filtered_hotels = []
    
    for hotel in hotels:
        total_price = extract_price_value(hotel['price'])
        
        if total_price is None:
            # Include hotels without price if no strict budget constraints
            if min_budget == 0 and max_budget == 0:
                filtered_hotels.append(hotel)
            continue
        
        per_night_price = total_price / max(nights, 1)
        
        # Check budget constraints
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
        # Validate and format dates
        checkin = validate_date_format(checkin)
        checkout = validate_date_format(checkout)
        
        # Ensure checkout is after checkin
        checkin_date = datetime.strptime(checkin, "%Y-%m-%d")
        checkout_date = datetime.strptime(checkout, "%Y-%m-%d")
        
        if checkout_date <= checkin_date:
            checkout_date = checkin_date + timedelta(days=1)
            checkout = checkout_date.strftime("%Y-%m-%d")
            print(f"⚠️ Adjusted checkout date to: {checkout}")
        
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
            print("⏳ Rate limit hit, waiting 30 seconds...")
            time.sleep(30)
            resp = requests.get(url, headers=HEADERS_HOTEL, params=params, timeout=20)
        
        if resp.status_code == 200:
            try:
                data = resp.json()
                if data.get("status"):
                    data_obj = data.get("data", {})
                    hotel_results = data_obj.get("hotels", [])
                    
                    if hotel_results:
                        parsed_hotels = parse_hotels_enhanced(hotel_results, limit)
                        return parsed_hotels
                    else:
                        return []
                else:
                    return []
                    
            except json.JSONDecodeError as e:
                return []
        else:
            return []
            
    except Exception as e:
        return []

def validate_date_format(date_str: str) -> str:
    """Validate and format date string"""
    try:
        parsed_date = datetime.strptime(date_str, "%Y-%m-%d")
        return parsed_date.strftime("%Y-%m-%d")
    except ValueError:
        try:
            parsed_date = parser.parse(date_str)
            return parsed_date.strftime("%Y-%m-%d")
        except:
            return datetime.now().strftime("%Y-%m-%d")

def parse_hotels_enhanced(hotel_results: list, limit: int) -> list[dict]:
    """Enhanced hotel parsing"""
    hotels = []
    
    for i, hotel_data in enumerate(hotel_results[:limit]):
        try:
            parsed_hotel = parse_from_accessibility_label(hotel_data)
            
            if not parsed_hotel:
                parsed_hotel = parse_from_property_object(hotel_data)
            
            if not parsed_hotel:
                parsed_hotel = parse_from_direct_fields(hotel_data)
            
            if parsed_hotel:
                hotels.append(parsed_hotel)
                
        except Exception as e:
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
                price_value = match.group(1).replace(',', '')  # Fixed the quote issue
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
        
    except Exception as e:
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
        
    except Exception as e:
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
        
    except Exception as e:
        return None

# ==================== ENHANCED MAIN ORCHESTRATOR ====================

def run_complete_travel_planner():
    """Enhanced main function with budget-aware planning"""
    print("🌍 AI-Powered Budget-Aware Travel Planning System")
    print("=" * 60)
    
    # Get user input
    user_input = input("🎯 Describe your travel plans: ").strip()
    
    if not user_input:
        print("❌ Please provide travel details")
        return
    
    print("\n🤖 Processing your request...")
    
    # Step 1: Parse user input with enhanced budget-aware LLM
    travel_plan = main_llm_coordinator(user_input)
    
    budget_config = BUDGET_CONFIGS[travel_plan.budget_preference]
    
    print(f"\n📋 Parsed Travel Plan:")
    print(f"   From: {travel_plan.origin_city}")
    print(f"   To: {travel_plan.destination_city}")
    print(f"   Departure: {travel_plan.departure_date}")
    print(f"   Return: {travel_plan.return_date or 'One-way'}")
    print(f"   Travelers: {travel_plan.adults} adults, {travel_plan.children} children")
    print(f"   Party Type: {travel_plan.party_type}")
    print(f"   🎯 Budget Level: {travel_plan.budget_preference.upper()}")
    print(f"   ✈️  Flight Class: {travel_plan.cabin_class}")
    print(f"   🏨 Hotel Budget: ${travel_plan.hotel_budget_min}-${travel_plan.hotel_budget_max}/night")
    print(f"   📝 {budget_config['description']}")
    
    # Step 2: Budget-Aware Flight Search
    print(f"\n✈️ SEARCHING {travel_plan.budget_preference.upper()} BUDGET FLIGHTS...")
    print("-" * 50)
    
    origin_airport = llm_get_airport_code(travel_plan.origin_city)
    dest_airport = llm_get_airport_code(travel_plan.destination_city)
    
    print(f"🛫 {origin_airport['code']} - {origin_airport['airport_name']}")
    print(f"🛬 {dest_airport['code']} - {dest_airport['airport_name']}")
    
    # Use budget-aware flight search
    flights = search_flights_budget_aware(
        origin_airport['code'],
        dest_airport['code'],
        travel_plan.departure_date,
        travel_plan.budget_preference,
        travel_plan.adults,
        travel_plan.children
    )
    
    # Display flights with budget context
    if flights:
        print(f"\n✅ Found {len(flights)} flights matching {travel_plan.budget_preference.upper()} budget:")
        print(f"{'Time':<12}{'Route':<12}{'Carrier':<20}{'Class':<12}{'Duration':<10}{'Stops':<10}{'Price':<12}{'Match':<15}")
        print("-" * 100)
        
        for flight in flights[:8]:  # Show top 8
            dep_time = flight["departure_time"][11:16] if len(flight["departure_time"]) > 10 else flight["departure_time"][:5]
            route = f"{flight['from_code']}→{flight['to_code']}"
            duration = f"{flight['duration_minutes']}m" if flight['duration_minutes'] > 0 else "N/A"
            stops = "Direct" if flight["is_direct"] else f"{flight['stops']} stop"
            price = f"${flight['price']}" if flight['price'] != "N/A" else "N/A"
            cabin = flight.get('searched_cabin', flight.get('cabin_class', 'ECONOMY'))
            budget_match = "Perfect" if flight.get('budget_score', 5) <= 2 else "Good" if flight.get('budget_score', 5) <= 3 else "OK"
            
            print(f"{dep_time:<12}{route:<12}{flight['carrier'][:19]:<20}{cabin:<12}{duration:<10}{stops:<10}{price:<12}{budget_match:<15}")
    else:
        print("❌ No flights found")
    
    # Step 3: Budget-Aware Hotel Search
    print(f"\n🏨 SEARCHING {travel_plan.budget_preference.upper()} BUDGET HOTELS...")
    print("-" * 50)
    
    try:
        # Use enhanced destination search
        dest_id = search_destination(travel_plan.destination_city, auto_select=True)
        
        if not dest_id:
            print("❌ Could not find destination for hotel search")
            return
        
        # Use return date if available, otherwise use departure date + 1 day
        checkout_date = travel_plan.return_date
        if not checkout_date:
            checkout_date = (datetime.strptime(travel_plan.departure_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        
        # Use budget-aware hotel search
        hotels = list_hotels_budget_aware(
            dest_id,
            travel_plan.departure_date,
            checkout_date,
            travel_plan.adults,
            travel_plan.budget_preference,
            limit=30
        )
        
        print(f"🔍 Found {len(hotels)} hotels matching {travel_plan.budget_preference.upper()} budget")
        
        # Display hotels with budget context
        if hotels:
            print(f"\n✅ Top {min(10, len(hotels))} {travel_plan.budget_preference.upper()} budget hotels in {travel_plan.destination_city}:")
            print("=" * 100)
            
            for i, hotel in enumerate(hotels[:10], 1):
                budget_match = hotel.get('budget_match', 'Unknown')
                budget_score = hotel.get('budget_score', 'N/A')
                
                print(f"{i}. {hotel['name']}")
                print(f"    📍 {hotel['address']}")
                print(f"    💰 {hotel['price']}")
                if 'per_night_price' in hotel:
                    print(f"    🌙 {hotel['per_night_price']}")
                if hotel.get('rating', 'Not rated') != 'Not rated':
                    print(f"    ⭐ {hotel['rating']}")
                print(f"    🎯 Budget Match: {budget_match}")
                if hotel['hotel_id'] != "N/A":
                    print(f"    🏨 ID: {hotel['hotel_id']}")
                print(f"    📊 Source: {hotel.get('source', 'unknown')}")
                print("-" * 80)
            
            # Show budget analysis
            print(f"\n🏷️ BUDGET ANALYSIS FOR {travel_plan.budget_preference.upper()} LEVEL:")
            print("-" * 50)
            
            budget_categories = {
                "Perfect Match": [],
                "Below Budget": [],
                "Slightly Above": [],
                "Above Budget": []
            }
            
            for hotel in hotels:
                match_level = hotel.get('budget_match', 'Unknown')
                if match_level in budget_categories:
                    budget_categories[match_level].append(hotel)
            
            for category, hotel_list in budget_categories.items():
                if hotel_list:
                    print(f"\n💰 {category.upper()} ({len(hotel_list)} hotels)")
                    for hotel in hotel_list[:3]:  # Show top 3 in each category
                        per_night = hotel.get('per_night_price', hotel['price'])
                        print(f"   • {hotel['name'][:50]} - {per_night}")
        else:
            print("❌ No hotels found matching budget criteria")
            print("💡 Suggestions:")
            print(f"   • Consider adjusting budget level (current: {travel_plan.budget_preference})")
            print("   • Try different travel dates")
            print("   • Check if destination name is correct")
            
    except Exception as e:
        print(f"❌ Hotel search error: {e}")
    
    # Step 4: Generate Budget-Aware Itinerary and Budget
    print(f"\n📝 GENERATING {travel_plan.budget_preference.upper()} BUDGET TRAVEL PLAN...")
    print("-" * 60)
    
    # Generate comprehensive travel plan with budget awareness
    duration = calculate_trip_duration(travel_plan.departure_date, travel_plan.return_date or travel_plan.departure_date)
    
    packing_result = generate_budget_aware_packing_list(
        travel_plan.origin_city,
        travel_plan.destination_city,
        travel_plan.departure_date,
        travel_plan.return_date or travel_plan.departure_date,
        travel_plan.party_type,
        travel_plan.adults + travel_plan.children,
        travel_plan.budget_preference
    )
    
    itinerary_result = generate_budget_aware_itinerary(
        travel_plan.origin_city,
        travel_plan.destination_city,
        travel_plan.departure_date,
        travel_plan.return_date or travel_plan.departure_date,
        travel_plan.party_type,
        travel_plan.adults + travel_plan.children,
        travel_plan.budget_preference
    )
    
    budget_result = calculate_detailed_budget(
        travel_plan.origin_city,
        travel_plan.destination_city,
        travel_plan.departure_date,
        travel_plan.return_date or travel_plan.departure_date,
        travel_plan.party_type,
        travel_plan.adults + travel_plan.children,
        travel_plan.budget_preference
    )
    
    # Display comprehensive results
    print(f"\n🧳 {travel_plan.budget_preference.upper()} BUDGET PACKING LIST:")
    print("-" * 40)
    for i, item in enumerate(packing_result["items"], 1):
        print(f"{i:2d}. {item}")
    
    print(f"\n🗓️ {travel_plan.budget_preference.upper()} BUDGET ITINERARY:")
    print("-" * 45)
    print(itinerary_result["itinerary"])
    
    print(f"\n💰 DETAILED {travel_plan.budget_preference.upper()} BUDGET BREAKDOWN:")
    print("-" * 50)
    print(budget_result["budget_breakdown"])
    
    # Show budget summary
    print(f"\n📊 BUDGET LEVEL SUMMARY:")
    print("-" * 30)
    print(f"🎯 Selected Level: {travel_plan.budget_preference.upper()}")
    print(f"✈️  Flight Class: {budget_config['flight_class']}")
    print(f"🏨 Hotel Range: ${budget_config['hotel_budget_per_night']['min']}-${budget_config['hotel_budget_per_night']['max']}/night")
    print(f"🍽️  Daily Food Budget: ${budget_config['daily_food_budget']}/person")
    print(f"🎭 Activity Budget: {int(budget_config['activity_budget_multiplier']*100)}% of standard")
    print(f"📝 {budget_config['description']}")
    
    print(f"\n🎉 Budget-aware travel planning complete! Have a great {travel_plan.budget_preference} trip!")

# ==================== BUDGET-AWARE CONTENT GENERATION ====================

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
    
    # Calculate budget multipliers based on level
    budget_multipliers = {
        "basic": {"flight": 0.8, "hotel": 0.7, "food": 0.8, "activities": 0.6, "transport": 0.8},
        "advance": {"flight": 1.0, "hotel": 1.0, "food": 1.0, "activities": 1.0, "transport": 1.0},
        "business": {"flight": 2.0, "hotel": 2.5, "food": 1.8, "activities": 2.0, "transport": 1.5}
    }
    
    multiplier = budget_multipliers[budget_preference]
    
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

if __name__ == "__main__":
    run_complete_travel_planner()