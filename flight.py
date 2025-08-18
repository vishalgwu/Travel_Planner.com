import os
import requests
import json
import time
from datetime import datetime, timedelta
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize OpenAI v1 client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# RapidAPI Booking.com credentials
RAPIDAPI_HOST_FLIGHT = os.getenv("RAPIDAPI_HOST_FLIGHT", "booking-com15.p.rapidapi.com")
RAPIDAPI_KEY  = os.getenv("RAPIDAPI_KEY")

HEADERS = {
    "x-rapidapi-key": RAPIDAPI_KEY,
    "x-rapidapi-host": RAPIDAPI_HOST_FLIGHT
}

def llm_get_user_inputs() -> dict:
    """
    Use LLM to collect and validate user travel requirements.
    """
    print("🤖 AI Travel Assistant: Let me help you plan your flight search!")
    
    # Get travel requirements from user
    travel_input = input("\nPlease tell me about your travel plans (departure city, destination, dates, preferences, etc.): ")
    
    prompt = f"""
    You are a travel planning assistant. Parse the user's travel request and extract the following information.
    If any information is missing, make reasonable suggestions or ask for clarification.
    
    User input: "{travel_input}"
    
    Please respond with ONLY valid JSON in this format:
    {{
        "origin_city": "<departure city>",
        "destination_city": "<arrival city>", 
        "departure_date": "<YYYY-MM-DD format>",
        "return_date": "<YYYY-MM-DD format or null for one-way>",
        "cabin_class": "<ECONOMY|PREMIUM_ECONOMY|BUSINESS|FIRST>",
        "adults": <number>,
        "children": <number>,
        "missing_info": ["<list of missing information>"],
        "suggestions": "<any helpful suggestions or clarifications needed>"
    }}
    
    Rules:
    - If dates are relative (like "next week", "tomorrow"), convert to actual YYYY-MM-DD format
    - If cabin class not specified, default to "ECONOMY"
    - If passenger count not specified, default to 1 adult, 0 children
    - Current date for reference: {datetime.now().strftime('%Y-%m-%d')}
    """
    
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    
    try:
        data = json.loads(response.choices[0].message.content)
        return data
    except json.JSONDecodeError:
        print("❌ Error parsing LLM response. Using fallback...")
        return get_manual_inputs()

def get_manual_inputs() -> dict:
    """
    Fallback method for manual input collection.
    """
    origin = input("From which city will you depart? ").strip()
    destination = input("To which city are you flying? ").strip()
    dep_date = input("Departure date (YYYY-MM-DD): ").strip()
    
    # Validate date
    try:
        datetime.strptime(dep_date, "%Y-%m-%d")
    except ValueError:
        print("❌ Invalid date format. Using tomorrow as default.")
        dep_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    
    return {
        "origin_city": origin,
        "destination_city": destination,
        "departure_date": dep_date,
        "return_date": None,
        "cabin_class": "ECONOMY",
        "adults": 1,
        "children": 0,
        "missing_info": [],
        "suggestions": ""
    }

def llm_get_airport_code(city_name: str, backup_search: bool = False) -> dict:
    """
    Use OpenAI LLM to determine the best airport for a given city.
    Returns the code in the format required by Booking.com API (XXX.AIRPORT)
    """
    prompt = f"""
    You are an aviation expert API. Find the best airport for: '{city_name}'
    
    {"This is a backup search - the primary airport may not have worked. Consider alternative airports in the region." if backup_search else ""}
    
    Rules:
    1. For major cities, use the main international airport
    2. If the city has multiple airports, choose the largest/most international one
    3. If the city has no airport, find the nearest major airport within reasonable distance
    4. Consider both domestic and international connectivity
    
    Respond with ONLY valid JSON:
    {{
        "code": "<3-letter IATA code>",
        "airport_name": "<Full airport name>",
        "city": "<City where airport is located>",
        "country": "<Country>",
        "distance_note": "<if different city, explain distance>",
        "airport_type": "<international/domestic/regional>",
        "alternatives": ["<other possible IATA codes for this region>"]
    }}
    
    Examples:
    - "Paris" → CDG (Charles de Gaulle)
    - "London" → LHR (Heathrow)
    - "Mumbai" → BOM (Chhatrapati Shivaji)
    - "Washington DC" → DCA (Reagan) or IAD (Dulles) 
    - "Small town" → nearest major airport with explanation
    """
    
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    
    try:
        return json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        return {
            "code": "UNK",
            "airport_name": "Unknown",
            "city": city_name,
            "country": "Unknown",
            "distance_note": "Could not determine airport",
            "airport_type": "unknown",
            "alternatives": []
        }

def llm_resolve_missing_info(missing_info: list, current_data: dict) -> dict:
    """
    Use LLM to help resolve missing travel information.
    """
    if not missing_info:
        return current_data
    
    print(f"\n🤖 I need some additional information: {', '.join(missing_info)}")
    additional_input = input("Please provide the missing details: ")
    
    prompt = f"""
    The user initially provided: {json.dumps(current_data, indent=2)}
    
    Missing information needed: {missing_info}
    User's additional input: "{additional_input}"
    
    Please update the original data with the new information and respond with the complete JSON:
    {{
        "origin_city": "<departure city>",
        "destination_city": "<arrival city>", 
        "departure_date": "<YYYY-MM-DD>",
        "return_date": "<YYYY-MM-DD or null>",
        "cabin_class": "<ECONOMY|PREMIUM_ECONOMY|BUSINESS|FIRST>",
        "adults": <number>,
        "children": <number>
    }}
    
    Current date for reference: {datetime.now().strftime('%Y-%m-%d')}
    """
    
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    
    try:
        return json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        print("❌ Could not parse updated information, using current data")
        return current_data

def search_flights(origin_code: str, dest_code: str, depart_date: str, 
                  cabin: str = "ECONOMY", adults: int = 1, children: int = 0) -> list[dict]:
    """
    Query the Booking.com API for flights with correct formatting.
    """
    try:
        # Validate date
        datetime.strptime(depart_date, "%Y-%m-%d")
        
        # Add .AIRPORT suffix if not present (required by Booking.com API)
        if not origin_code.endswith('.AIRPORT'):
            origin_code = f"{origin_code}.AIRPORT"
        if not dest_code.endswith('.AIRPORT'):
            dest_code = f"{dest_code}.AIRPORT"
        
        url = f"https://{RAPIDAPI_HOST_FLIGHT}/api/v1/flights/searchFlights"
        
        # Format children parameter correctly
        children_param = f"0%2C17" if children > 0 else "0%2C17"
        
        params = {
            "fromId": origin_code,
            "toId": dest_code,
            "departDate": depart_date,
            "pageNo": 1,
            "adults": adults,
            "children": children_param,
            "sort": "BEST",
            "cabinClass": cabin.upper(),
            "currency_code": "USD"
        }
        
        print(f"\n🔍 Searching flights from {origin_code} to {dest_code}...")
        print(f"📅 Date: {depart_date} | 👥 Adults: {adults}, Children: {children} | 🎫 Class: {cabin}")
        
        # Add delay to avoid rate limiting
        time.sleep(2)
        
        resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
        
        # Check for rate limiting
        if resp.status_code == 429:
            print("⏳ Rate limit hit, waiting 10 seconds...")
            time.sleep(10)
            resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
        
        resp.raise_for_status()
        
        response_data = resp.json()
        print(f"📊 API Response Status: {response_data.get('status', 'Unknown')}")
        
        flights = parse_flight_response(response_data)
        
        # If no flights found, try alternative search strategies
        if not flights:
            print("⚠️  No flights found with current parameters. Trying alternative search...")
            return try_alternative_search(origin_code, dest_code, depart_date, cabin, adults, children)
        
        return flights
        
    except Exception as e:
        print(f"❌ Error searching flights: {str(e)}")
        return []

def try_alternative_search(origin_code: str, dest_code: str, depart_date: str, 
                         cabin: str, adults: int, children: int) -> list[dict]:
    """
    Try alternative search strategies when initial search fails.
    """
    alternatives = []
    
    # Try with flexible parameters
    try:
        print("🔄 Trying with more flexible search parameters...")
        time.sleep(3)  # Longer delay for alternative search
        
        url = f"https://{RAPIDAPI_HOST}/api/v1/flights/searchFlights"
        params = {
            "fromId": origin_code,
            "toId": dest_code,
            "departDate": depart_date,
            "pageNo": 1,
            "adults": adults,
            "children": "0%2C17",
            "sort": "PRICE",  # Try price sorting instead of best
            "cabinClass": "ECONOMY",  # Default to economy
            "currency_code": "USD"
        }
        
        resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
        
        if resp.status_code == 429:
            print("⏳ Rate limit hit again, waiting longer...")
            time.sleep(15)
            resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
        
        if resp.status_code == 200:
            response_data = resp.json()
            print(f"📊 Alternative Search Status: {response_data.get('status', 'Unknown')}")
            alternatives = parse_flight_response(response_data)
            
    except Exception as e:
        print(f"⚠️  Alternative search also failed: {str(e)}")
    
    return alternatives

def parse_flight_response(data: dict) -> list[dict]:
    """
    Enhanced flight response parser with better error handling.
    """
    flights = []
    
    # Check if API call was successful
    if not data.get("status"):
        print(f"❌ API returned unsuccessful status. Message: {data.get('message', 'No message')}")
        return flights
        
    flight_data = data.get("data", {})
    if not flight_data:
        print("❌ No flight data in response")
        return flights
        
    offers = flight_data.get("flightOffers", [])
    if not offers:
        print("❌ No flight offers found")
        # Print available data for debugging
        if flight_data.get("aggregation"):
            total_count = flight_data["aggregation"].get("totalCount", 0)
            print(f"📊 Total flights in system: {total_count}")
        return flights
    
    print(f"✅ Found {len(offers)} flight offers")
    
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
                "total_time_minutes": first_segment.get("totalTime", 0) // 60,
                "is_direct": len(segments) == 1 and len(legs) == 1,
                "stops": max(0, len(segments) - 1),
                "cabin_class": leg.get("cabinClass", "ECONOMY"),
                "price": offer.get("priceBreakdown", {}).get("total", {}).get("value", "N/A")
            }
            flights.append(flight_info)
            
        except Exception as e:
            print(f"⚠️  Error parsing flight offer: {str(e)}")
            continue
    
    return flights

def display_flights(flights: list[dict]) -> None:
    """
    Enhanced flight display with better formatting and more information.
    """
    if not flights:
        print("\n❌ No flights found.")
        print("\n💡 Suggestions:")
        print("   • Try different dates (weekdays are often cheaper)")
        print("   • Consider nearby airports")
        print("   • Check if the route requires connections")
        return
    
    print(f"\n✅ Found {len(flights)} flights:")
    print("=" * 120)
    print(f"{'Departure':<10}{'Arrival':<10}{'Route':<12}{'Carrier':<20}{'Flight':<8}{'Duration':<10}{'Stops':<10}{'Class':<12}{'Price':<10}")
    print("=" * 120)
    
    for flight in flights:
        # Format times
        dep_time = flight["departure_time"][11:16] if len(flight["departure_time"]) > 10 else flight["departure_time"]
        arr_time = flight["arrival_time"][11:16] if len(flight["arrival_time"]) > 10 else flight["arrival_time"]
        
        # Format route
        route = f"{flight['from_code']}→{flight['to_code']}"
        
        # Format stops
        stops_text = "Direct" if flight["is_direct"] else f"{flight['stops']} stop{'s' if flight['stops'] > 1 else ''}"
        
        # Format duration
        duration = f"{flight['total_time_minutes']}m" if flight['total_time_minutes'] > 0 else "N/A"
        
        # Format price
        price = f"${flight['price']}" if flight.get('price') and flight['price'] != "N/A" else "N/A"
        
        print(f"{dep_time:<10}{arr_time:<10}{route:<12}{flight['carrier'][:19]:<20}"
              f"{flight['flight_number']:<8}{duration:<10}{stops_text:<10}{flight['cabin_class']:<12}{price:<10}")

def main():
    """
    Enhanced main function with LLM-powered travel planning.
    """
    print("🛫 Welcome to AI-Powered Flight Search!")
    print("=" * 50)
    
    # Get user inputs via LLM
    travel_data = llm_get_user_inputs()
    
    # Display parsed information
    print(f"\n📋 Travel Summary:")
    print(f"   From: {travel_data['origin_city']}")
    print(f"   To: {travel_data['destination_city']}")
    print(f"   Date: {travel_data['departure_date']}")
    print(f"   Class: {travel_data['cabin_class']}")
    print(f"   Passengers: {travel_data['adults']} adult(s), {travel_data['children']} child(ren)")
    
    if travel_data.get('suggestions'):
        print(f"   💡 Note: {travel_data['suggestions']}")
    
    
    if travel_data.get('missing_info'):
        travel_data = llm_resolve_missing_info(travel_data['missing_info'], travel_data)
    
    
    print(f"\n🔄 Finding best airport for {travel_data['origin_city']}...")
    origin_airport = llm_get_airport_code(travel_data['origin_city'])
    print(f"✅ Origin: {origin_airport['code']} - {origin_airport['airport_name']}")
    if origin_airport.get('distance_note'):
        print(f"   📍 {origin_airport['distance_note']}")
    
    print(f"\n🔄 Finding best airport for {travel_data['destination_city']}...")
    dest_airport = llm_get_airport_code(travel_data['destination_city'])
    print(f"✅ Destination: {dest_airport['code']} - {dest_airport['airport_name']}")
    if dest_airport.get('distance_note'):
        print(f"   📍 {dest_airport['distance_note']}")
    
    
    flights = search_flights(
        origin_airport['code'],
        dest_airport['code'],
        travel_data['departure_date'],
        travel_data['cabin_class'],
        travel_data['adults'],
        travel_data['children']
    )
    
    
    if not flights and origin_airport.get('alternatives'):
        print(f"\n🔄 Trying alternative airports for {travel_data['origin_city']}...")
        for alt_code in origin_airport['alternatives'][:2]:  
            print(f"   Trying {alt_code}...")
            time.sleep(3)  # Rate limiting delay
            flights = search_flights(
                alt_code,
                dest_airport['code'],
                travel_data['departure_date'],
                travel_data['cabin_class'],
                travel_data['adults'],
                travel_data['children']
            )
            if flights:
                print(f"   ✅ Found flights using {alt_code}")
                break
    
    # Display results
    display_flights(flights)
    
    # Offer additional suggestions if no flights found
    if not flights:
        print(f"\n🤖 Let me suggest some alternatives...")
        suggest_alternatives(travel_data, origin_airport, dest_airport)

def suggest_alternatives(travel_data: dict, origin_airport: dict, dest_airport: dict):
    """
    Use LLM to suggest alternative travel options when no flights are found.
    """
    prompt = f"""
    No flights were found for this search:
    - From: {travel_data['origin_city']} ({origin_airport['code']})
    - To: {travel_data['destination_city']} ({dest_airport['code']}) 
    - Date: {travel_data['departure_date']}
    - Class: {travel_data['cabin_class']}
    
    Please provide helpful suggestions for alternative approaches. Consider:
    1. Alternative airports in both cities
    2. Nearby dates that might have better availability
    3. Connection cities that might work better
    4. Different cabin classes
    5. Booking directly with airlines
    
    Provide 3-5 practical suggestions in a friendly, helpful tone.
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        
        suggestions = response.choices[0].message.content
        print("\n💡 Alternative Suggestions:")
        print(suggestions)
        
    except Exception as e:
        print(f"⚠️  Could not generate suggestions: {str(e)}")
        print("\n💡 General Suggestions:")
        print("   • Try searching for flights on different dates")
        print("   • Consider booking connecting flights separately")
        print("   • Check airline websites directly")
        print("   • Look into nearby airports in both cities")

if __name__ == "__main__":
    main()
    
    