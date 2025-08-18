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
from typing import Dict, List, Optional
import streamlit as st
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Initialize APIs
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

# Budget Configurations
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

class TravelPlan(BaseModel):
    origin_city: str = Field(description="Departure city")
    destination_city: str = Field(description="Destination city")
    departure_date: str = Field(description="Departure date in YYYY-MM-DD format")
    return_date: Optional[str] = Field(description="Return date in YYYY-MM-DD format or null for one-way", default=None)
    adults: int = Field(description="Number of adults", default=1)
    children: int = Field(description="Number of children", default=0)
    party_type: str = Field(description="Type of travelers: solo, family, or friends")
    budget_preference: str = Field(description="Budget level: basic, advance, or business")
    cabin_class: str = Field(description="Flight cabin class based on budget", default="ECONOMY")
    hotel_budget_min: float = Field(description="Minimum hotel budget per night based on budget level", default=0)
    hotel_budget_max: float = Field(description="Maximum hotel budget per night based on budget level", default=0)

def detect_travel_companions(user_input: str) -> dict:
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

def detect_budget_from_input(user_input: str) -> Optional[str]:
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

def main_llm_coordinator(user_input: str, detected_budget: str, companion_info: dict) -> TravelPlan:
    budget_config = BUDGET_CONFIGS[detected_budget]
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
        return TravelPlan(**data)
    except (json.JSONDecodeError, Exception) as e:
        raise ValueError(f"LLM parsing failed: {e}")

def get_interactive_plan(user_input: str, budget_preference: str, companion_info: dict) -> TravelPlan:
    budget_config = BUDGET_CONFIGS[budget_preference]
    words = user_input.lower().split()
    default_origin = ""
    default_dest = ""
    default_date = ""
    default_adults = companion_info['total_people']
    default_children = 0
    default_party = companion_info['party_type']
    if "from" in words:
        from_idx = words.index("from")
        if from_idx + 1 < len(words):
            potential_origin = " ".join(words[from_idx+1:from_idx+3]).replace("to", "").strip()
            if "mew york" in potential_origin:
                potential_origin = "new york"
            default_origin = potential_origin
    if "to" in words:
        to_idx = words.index("to")
        if to_idx + 1 < len(words):
            default_dest = " ".join(words[to_idx+1:to_idx+3]).strip()
    date_pattern = r'\d{4}-\d{2}-\d{2}'
    dates = re.findall(date_pattern, user_input)
    if dates:
        default_date = dates[0]
    with st.form(key="interactive_plan_form"):
        origin = st.text_input("From which city?", value=default_origin or "New York")
        dest = st.text_input("To which city?", value=default_dest or "Tokyo")
        dep_date = st.date_input("Departure date", value=parser.parse(default_date) if default_date else datetime.now() + timedelta(days=30))
        ret_date = st.date_input("Return date (leave blank for one-way)", value=None)
        adults = st.number_input("Number of adults", min_value=1, value=default_adults)
        children = st.number_input("Number of children", min_value=0, value=default_children)
        party = st.selectbox("Travel type", options=["solo", "family", "friends"], index=["solo", "family", "friends"].index(default_party))
        submit = st.form_submit_button("Submit Details")
    if not submit:
        st.stop()
    dep_date_str = dep_date.strftime("%Y-%m-%d")
    ret_date_str = ret_date.strftime("%Y-%m-%d") if ret_date else None
    return TravelPlan(
        origin_city=origin,
        destination_city=dest,
        departure_date=dep_date_str,
        return_date=ret_date_str,
        adults=adults,
        children=children,
        party_type=party,
        budget_preference=budget_preference,
        cabin_class=budget_config['flight_class'],
        hotel_budget_min=budget_config['hotel_budget_per_night']['min'],
        hotel_budget_max=budget_config['hotel_budget_per_night']['max']
    )

def llm_get_airport_code(city_name: str) -> dict:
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
    budget_config = BUDGET_CONFIGS[budget_preference]
    primary_cabin = budget_config['flight_class']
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

def calculate_flight_budget_score(flight: dict, budget_preference: str) -> int:
    cabin_scores = {
        "ECONOMY": {"basic": 1, "advance": 2, "business": 3},
        "PREMIUM_ECONOMY": {"basic": 4, "advance": 1, "business": 2},
        "BUSINESS": {"basic": 5, "advance": 4, "business": 1},
        "FIRST": {"basic": 6, "advance": 5, "business": 1}
    }
    cabin = flight.get('searched_cabin', 'ECONOMY')
    return cabin_scores.get(cabin, {}).get(budget_preference, 5)

def search_flights(origin_code: str, dest_code: str, depart_date: str, cabin: str = "ECONOMY", adults: int = 1, children: int = 0) -> list[dict]:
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
        st.warning(f"Flight search error: {e}")
        return []

def parse_flight_response(data: dict) -> list[dict]:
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

def search_destination(query: str, auto_select: bool = True) -> Optional[str]:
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
        selected = results[0]
        return selected["dest_id"]
    except Exception as e:
        st.warning(f"Destination search failed: {e}")
        return None

def list_hotels_budget_aware(dest_id: str, checkin: str, checkout: str, adults: int = 1, 
                            budget_preference: str = "advance", limit: int = 30) -> list[dict]:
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

def calculate_hotel_budget_score(hotel: dict, budget_preference: str, nights: int) -> Optional[int]:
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

def get_budget_match_level(hotel: dict, budget_config: dict, nights: int) -> str:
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
    try:
        start = parser.parse(start_date).date()
        end = parser.parse(end_date).date()
        return (end - start).days + 1
    except:
        return 1

def extract_price_value(price_str: str) -> Optional[float]:
    if not price_str or price_str == "Price not available":
        return None
    price_match = re.search(r'(\d+(?:\.\d+)?)', price_str.replace(',', ''))
    if price_match:
        return float(price_match.group(1))
    return None

def filter_hotels_by_budget(hotels: list[dict], min_budget: float = 0, max_budget: float = 0, nights: int = 1) -> list[dict]:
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
    try:
        checkin = validate_date_format(checkin)
        checkout = validate_date_format(checkout)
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
            data = resp.json()
            if data.get("status"):
                data_obj = data.get("data", {})
                hotel_results = data_obj.get("hotels", [])
                if hotel_results:
                    return parse_hotels_enhanced(hotel_results, limit)
                else:
                    return []
            else:
                return []
        else:
            return []
    except Exception as e:
        st.warning(f"Hotel search error: {e}")
        return []

def validate_date_format(date_str: str) -> str:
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
        except Exception:
            continue
    return hotels

def parse_from_accessibility_label(hotel_data: dict) -> Optional[dict]:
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

def parse_from_property_object(hotel_data: dict) -> Optional[dict]:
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

def parse_from_direct_fields(hotel_data: dict) -> Optional[dict]:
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
    duration = calculate_trip_duration(start_date, end_date)
    nights = max(duration - 1, 0)
    budget_config = BUDGET_CONFIGS[budget_preference]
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

# Mock data for developer mode
MOCK_FLIGHTS = [
    {"departure_time": "2025-10-10T08:00:00", "from_code": "NRT", "to_code": "CDG", "carrier": "Air France", "searched_cabin": "ECONOMY", "duration_minutes": 720, "is_direct": False, "stops": 1, "price": 800, "budget_score": 2},
    # Add more mock flights as needed
]

MOCK_HOTELS = [
    {"name": "Mock Hotel 1", "address": "Paris Center", "price": "$1000 USD", "rating": "4 stars", "hotel_id": "123", "source": "mock", "budget_match": "Perfect Match", "per_night_price": "$200/night", "budget_score": 1},
    # Add more mock hotels
]

MOCK_PACKING = {"items": ["Item 1", "Item 2"] * 6}

MOCK_ITINERARY = {"itinerary": "Day 1: ...\nDay 2: ..."}

MOCK_BUDGET = {"budget_breakdown": "Flights: $800\nTotal: $2000"}

# Streamlit App
st.set_page_config(page_title="AI Travel Planner", layout="wide")

st.header("🌍 AI-Powered Budget-Aware Travel Planning System")

# Sidebar
with st.sidebar:
    st.subheader("Quick Overrides")
    sidebar_budget = st.selectbox("Budget Level", options=["basic", "advance", "business"], key="sidebar_budget")
    sidebar_adults = st.number_input("Adults", min_value=1, value=1, key="sidebar_adults")
    sidebar_children = st.number_input("Children", min_value=0, value=0, key="sidebar_children")
    developer_mode = st.checkbox("Developer Mode (Mock APIs)")

# Session state initialization
if "step" not in st.session_state:
    st.session_state.step = "input"
if "travel_plan" not in st.session_state:
    st.session_state.travel_plan = None
if "origin_airport" not in st.session_state:
    st.session_state.origin_airport = None
if "dest_airport" not in st.session_state:
    st.session_state.dest_airport = None
if "flights" not in st.session_state:
    st.session_state.flights = None
if "hotels" not in st.session_state:
    st.session_state.hotels = None
if "packing_list" not in st.session_state:
    st.session_state.packing_list = None
if "itinerary" not in st.session_state:
    st.session_state.itinerary = None
if "budget_breakdown" not in st.session_state:
    st.session_state.budget_breakdown = None

# Progress navigator
steps = ["Input Travel Details", "Complete Information", "Create Travel Plan", "Search & Results"]
current_index = steps.index(st.session_state.step.capitalize().replace("_", " ")) if st.session_state.step in [s.lower().replace(" ", "_") for s in steps] else 0
st.write("**Progress:**")
for i, s in enumerate(steps):
    if i < current_index:
        st.write(f"✅ {s}")
    elif i == current_index:
        st.write(f"🔄 {s}")
    else:
        st.write(f"⏳ {s}")

user_input = st.text_area("🎯 Describe your travel plans:", height=100)

if st.button("Plan Trip"):
    if not user_input:
        st.warning("Please provide travel details")
    else:
        with st.spinner("Processing your request..."):
            st.session_state.step = "complete_information"
            companion_info = detect_travel_companions(user_input)
            detected_budget = detect_budget_from_input(user_input)
            if not detected_budget:
                st.info("Budget preference not clearly specified.")
                detected_budget = sidebar_budget  # Use sidebar as fallback
            else:
                st.info(f"Detected budget: {detected_budget.upper()}")
            budget_preference = detected_budget or sidebar_budget
            try:
                travel_plan = main_llm_coordinator(user_input, budget_preference, companion_info)
                st.session_state.travel_plan = travel_plan
            except ValueError as e:
                st.warning(str(e))
                st.info("Falling back to interactive form.")
                travel_plan = get_interactive_plan(user_input, budget_preference, companion_info)
                st.session_state.travel_plan = travel_plan
            st.session_state.step = "create_travel_plan"
            if travel_plan:
                # Override with sidebar if changed
                travel_plan.budget_preference = sidebar_budget
                travel_plan.adults = sidebar_adults
                travel_plan.children = sidebar_children
                budget_config = BUDGET_CONFIGS[travel_plan.budget_preference]
                travel_plan.cabin_class = budget_config['flight_class']
                travel_plan.hotel_budget_min = budget_config['hotel_budget_per_night']['min']
                travel_plan.hotel_budget_max = budget_config['hotel_budget_per_night']['max']
                # Display parsed plan
                with st.expander("📋 Parsed Travel Plan", expanded=True):
                    st.write(f"From: {travel_plan.origin_city}")
                    st.write(f"To: {travel_plan.destination_city}")
                    st.write(f"Departure: {travel_plan.departure_date}")
                    st.write(f"Return: {travel_plan.return_date or 'One-way'}")
                    st.write(f"Travelers: {travel_plan.adults} adults, {travel_plan.children} children")
                    st.write(f"Party Type: {travel_plan.party_type}")
                    st.write(f"Budget Level: {travel_plan.budget_preference.upper()}")
                    st.write(f"Flight Class: {travel_plan.cabin_class}")
                    st.write(f"Hotel Budget: ${travel_plan.hotel_budget_min}-${travel_plan.hotel_budget_max}/night")
                    st.write(f"{budget_config['description']}")
                st.session_state.step = "search_results"
                # Flights
                with st.spinner(f"✈️ SEARCHING {travel_plan.budget_preference.upper()} BUDGET FLIGHTS..."):
                    origin_airport = llm_get_airport_code(travel_plan.origin_city)
                    dest_airport = llm_get_airport_code(travel_plan.destination_city)
                    st.session_state.origin_airport = origin_airport
                    st.session_state.dest_airport = dest_airport
                    st.write(f"🛫 {origin_airport['code']} - {origin_airport['airport_name']}")
                    st.write(f"🛬 {dest_airport['code']} - {dest_airport['airport_name']}")
                    if developer_mode:
                        flights = MOCK_FLIGHTS
                    else:
                        flights = search_flights_budget_aware(
                            origin_airport['code'],
                            dest_airport['code'],
                            travel_plan.departure_date,
                            travel_plan.budget_preference,
                            travel_plan.adults,
                            travel_plan.children
                        )
                    st.session_state.flights = flights
                # Hotels
                with st.spinner(f"🏨 SEARCHING {travel_plan.budget_preference.upper()} BUDGET HOTELS..."):
                    dest_id = search_destination(travel_plan.destination_city)
                    if not dest_id:
                        st.error("Could not find destination for hotel search.")
                    else:
                        checkout_date = travel_plan.return_date
                        if not checkout_date:
                            checkout_date = (datetime.strptime(travel_plan.departure_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
                        if developer_mode:
                            hotels = MOCK_HOTELS
                        else:
                            hotels = list_hotels_budget_aware(
                                dest_id,
                                travel_plan.departure_date,
                                checkout_date,
                                travel_plan.adults,
                                travel_plan.budget_preference,
                                limit=30
                            )
                        st.session_state.hotels = hotels
                # Generated content
                with st.spinner(f"📝 GENERATING {travel_plan.budget_preference.upper()} BUDGET TRAVEL PLAN..."):
                    end_date = travel_plan.return_date or travel_plan.departure_date
                    if developer_mode:
                        packing_result = MOCK_PACKING
                        itinerary_result = MOCK_ITINERARY
                        budget_result = MOCK_BUDGET
                    else:
                        packing_result = generate_budget_aware_packing_list(
                            travel_plan.origin_city,
                            travel_plan.destination_city,
                            travel_plan.departure_date,
                            end_date,
                            travel_plan.party_type,
                            travel_plan.adults + travel_plan.children,
                            travel_plan.budget_preference
                        )
                        itinerary_result = generate_budget_aware_itinerary(
                            travel_plan.origin_city,
                            travel_plan.destination_city,
                            travel_plan.departure_date,
                            end_date,
                            travel_plan.party_type,
                            travel_plan.adults + travel_plan.children,
                            travel_plan.budget_preference
                        )
                        budget_result = calculate_detailed_budget(
                            travel_plan.origin_city,
                            travel_plan.destination_city,
                            travel_plan.departure_date,
                            end_date,
                            travel_plan.party_type,
                            travel_plan.adults + travel_plan.children,
                            travel_plan.budget_preference
                        )
                    st.session_state.packing_list = packing_result
                    st.session_state.itinerary = itinerary_result
                    st.session_state.budget_breakdown = budget_result
            st.success("Planning complete!")

# Display results if available
if st.session_state.travel_plan:
    # Flights section
    if st.session_state.flights is not None:
        flights = st.session_state.flights
        if flights:
            flight_data = []
            for flight in flights:
                dep_time = flight["departure_time"][11:16] if len(flight["departure_time"]) > 10 else flight["departure_time"][:5]
                route = f"{flight['from_code']}→{flight['to_code']}"
                duration = f"{flight['duration_minutes']}m" if flight['duration_minutes'] > 0 else "N/A"
                stops = "Direct" if flight["is_direct"] else f"{flight['stops']} stop"
                price = f"${flight['price']}" if flight['price'] != 'N/A' else 'N/A'
                cabin = flight.get('searched_cabin', flight.get('cabin_class', 'ECONOMY'))
                budget_match = "Perfect" if flight.get('budget_score', 5) <= 2 else "Good" if flight.get('budget_score', 5) <= 3 else "OK"
                flight_data.append({
                    "Time": dep_time,
                    "Route": route,
                    "Carrier": flight['carrier'],
                    "Class": cabin,
                    "Duration": duration,
                    "Stops": stops,
                    "Price": price,
                    "Match": budget_match
                })
            st.subheader("✈️ Flights")
            st.dataframe(flight_data)
        else:
            st.warning("No flights found. Try adjusting budget, dates, or destination.")

    # Hotels section
    if st.session_state.hotels is not None:
        hotels = st.session_state.hotels
        if hotels:
            st.subheader("🏨 Hotels")
            for hotel in hotels[:10]:
                with st.container():
                    st.write(f"**{hotel['name']}**")
                    st.write(f"📍 {hotel['address']}")
                    st.write(f"💰 {hotel['price']} {hotel.get('per_night_price', '')}")
                    st.write(f"⭐ {hotel.get('rating', 'Not rated')}")
                    st.write(f"🎯 Budget Match: {hotel['budget_match']}")
                    st.write(f"🏨 ID: {hotel['hotel_id']}")
                    st.write(f"Source: {hotel['source']}")
                    st.markdown("---")
            # Budget Analysis
            st.subheader("🏷️ Budget Analysis")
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
                    st.write(f"**{category.upper()} ({len(hotel_list)} hotels)**")
                    for hotel in hotel_list[:3]:
                        per_night = hotel.get('per_night_price', hotel['price'])
                        st.write(f"• {hotel['name'][:50]} - {per_night}")
        else:
            st.warning("No hotels found. Try adjusting budget, dates, or destination.")

    # Packing list
    if st.session_state.packing_list:
        st.subheader(f"🧳 {st.session_state.travel_plan.budget_preference.upper()} BUDGET PACKING LIST")
        for i, item in enumerate(st.session_state.packing_list["items"], 1):
            st.write(f"{i}. {item}")

    # Itinerary
    if st.session_state.itinerary:
        st.subheader(f"🗓️ {st.session_state.travel_plan.budget_preference.upper()} BUDGET ITINERARY")
        st.text(st.session_state.itinerary["itinerary"])
        st.download_button("Download Itinerary", st.session_state.itinerary["itinerary"], file_name="itinerary.txt")

    # Budget breakdown
    if st.session_state.budget_breakdown:
        st.subheader(f"💰 DETAILED {st.session_state.travel_plan.budget_preference.upper()} BUDGET BREAKDOWN")
        st.text(st.session_state.budget_breakdown["budget_breakdown"])
        st.download_button("Download Budget", st.session_state.budget_breakdown["budget_breakdown"], file_name="budget.txt")