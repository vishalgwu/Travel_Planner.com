# improved_booking_with_destination_selection.py
import os
import requests
import re
from dotenv import load_dotenv

load_dotenv()
RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY")
RAPIDAPI_HOST_HOTEL = os.getenv("RAPIDAPI_HOST_HOTEL")

HEADERS = {
    "x-rapidapi-key": RAPIDAPI_KEY,
    "x-rapidapi-host": RAPIDAPI_HOST_HOTEL
}

def search_destination(query: str) -> str:
    """
    Call /api/v1/hotels/searchDestination to get a dest_id for a given city/query.
    Now allows user to select the correct destination from multiple options.
    """
    url = f"https://{RAPIDAPI_HOST_HOTEL}/api/v1/hotels/searchDestination"
    params = {"query": query}
    resp = requests.get(url, headers=HEADERS, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    
    print(f"🔍 API Response Status: {data.get('status')}")
    
    if not data.get("status"):
        raise ValueError(f"API returned error: {data.get('message')}")
    
    results = data.get("data", [])
    if not results:
        raise ValueError(f"No destinations found for '{query}'")
    
    print(f"\n✅ Found {len(results)} destinations for '{query}':")
    print("=" * 80)
    
    # Display all destinations with more details
    for i, dest in enumerate(results):
        country = dest.get('country', 'Unknown Country')
        region = dest.get('region', '')
        hotels_count = dest.get('hotels', 0)
        
        print(f"{i+1}. {dest['name']}")
        print(f"   🌍 Country: {country}")
        if region:
            print(f"   📍 Region: {region}")
        print(f"   🏨 Available hotels: {hotels_count}")
        print(f"   🆔 Destination ID: {dest['dest_id']}")
        print("-" * 60)
    
    # Let user choose the correct destination
    while True:
        try:
            choice = input(f"\nSelect destination (1-{len(results)}) or 'q' to quit: ").strip()
            
            if choice.lower() == 'q':
                raise KeyboardInterrupt("User chose to quit")
                
            choice_idx = int(choice) - 1
            
            if 0 <= choice_idx < len(results):
                selected_dest = results[choice_idx]
                print(f"\n✅ Selected: {selected_dest['name']} ({selected_dest.get('country', 'Unknown')})")
                return selected_dest["dest_id"]
            else:
                print(f"❌ Please enter a number between 1 and {len(results)}")
                
        except ValueError:
            print("❌ Please enter a valid number")
        except KeyboardInterrupt:
            print("\n👋 Search cancelled by user")
            exit()

def extract_price_value(price_str: str) -> float:
    """
    Extract numeric price value from price string.
    Examples: "$1648 USD" -> 1648.0, "Price not available" -> None
    Note: This extracts the TOTAL price for the entire stay, not per night.
    """
    if not price_str or price_str == "Price not available":
        return None
    
    # Use regex to find numbers in the price string
    price_match = re.search(r'(\d+(?:\.\d+)?)', price_str.replace(',', ''))
    if price_match:
        return float(price_match.group(1))
    return None

def filter_hotels_by_budget(hotels: list[dict], min_budget: float = None, max_budget: float = None, 
                          checkin: str = None, checkout: str = None) -> list[dict]:
    """
    Filter hotels based on budget constraints (per night).
    
    Args:
        hotels: List of hotel dictionaries
        min_budget: Minimum price per night (optional)
        max_budget: Maximum price per night (optional)
        checkin: Check-in date to calculate nights
        checkout: Check-out date to calculate nights
    
    Returns:
        Filtered list of hotels
    """
    if not min_budget and not max_budget:
        return hotels
    
    # Calculate number of nights
    nights = 1  # Default fallback
    if checkin and checkout:
        try:
            from datetime import datetime
            checkin_date = datetime.strptime(checkin, '%Y-%m-%d')
            checkout_date = datetime.strptime(checkout, '%Y-%m-%d')
            nights = (checkout_date - checkin_date).days
        except ValueError:
            print("   ⚠️ Could not parse dates. Using 1 night for calculation.")
    
    filtered_hotels = []
    skipped_count = 0
    
    print(f"\n💰 Filtering hotels by budget (per night):")
    print(f"   📅 Stay duration: {nights} nights")
    if min_budget:
        print(f"   💵 Minimum per night: ${min_budget} (Total: ${min_budget * nights})")
    if max_budget:
        print(f"   💵 Maximum per night: ${max_budget} (Total: ${max_budget * nights})")
    
    for hotel in hotels:
        total_price = extract_price_value(hotel['price'])
        
        if total_price is None:
            print(f"   ⚠️ Skipping {hotel['name'][:30]}... (no price available)")
            skipped_count += 1
            continue
        
        # Calculate per-night price
        per_night_price = total_price / nights
        
        # Check budget constraints (per night)
        within_budget = True
        
        if min_budget and per_night_price < min_budget:
            within_budget = False
        
        if max_budget and per_night_price > max_budget:
            within_budget = False
        
        if within_budget:
            filtered_hotels.append(hotel)
            print(f"   ✅ {hotel['name'][:40]}... - ${per_night_price:.0f}/night (${total_price:.0f} total)")
        else:
            print(f"   ❌ {hotel['name'][:40]}... - ${per_night_price:.0f}/night (${total_price:.0f} total) - outside budget")
    
    print(f"\n📊 Budget filtering results:")
    print(f"   ✅ {len(filtered_hotels)} hotels within budget")
    print(f"   ❌ {len(hotels) - len(filtered_hotels) - skipped_count} hotels outside budget")
    if skipped_count > 0:
        print(f"   ⚠️ {skipped_count} hotels skipped (no price)")
    
    return filtered_hotels

def categorize_hotels_by_budget(hotels: list[dict], checkin: str = None, checkout: str = None) -> dict:
    """
    Categorize hotels into budget ranges based on per-night pricing.
    
    Returns:
        Dictionary with budget categories and their hotels
    """
    # Calculate number of nights
    nights = 1
    if checkin and checkout:
        try:
            from datetime import datetime
            checkin_date = datetime.strptime(checkin, '%Y-%m-%d')
            checkout_date = datetime.strptime(checkout, '%Y-%m-%d')
            nights = (checkout_date - checkin_date).days
        except ValueError:
            nights = 1
    
    categories = {
        "budget": {"range": "Under $100/night", "hotels": []},
        "mid_range": {"range": "$100 - $200/night", "hotels": []},
        "upscale": {"range": "$200 - $400/night", "hotels": []},
        "luxury": {"range": "$400+/night", "hotels": []}
    }
    
    for hotel in hotels:
        total_price = extract_price_value(hotel['price'])
        
        if total_price is None:
            continue
        
        per_night_price = total_price / nights
        
        # Add per-night price info to hotel
        hotel_with_per_night = hotel.copy()
        hotel_with_per_night['per_night_price'] = f"${per_night_price:.0f}/night"
        hotel_with_per_night['total_price'] = hotel['price']
        
        if per_night_price < 100:
            categories["budget"]["hotels"].append(hotel_with_per_night)
        elif per_night_price < 200:
            categories["mid_range"]["hotels"].append(hotel_with_per_night)
        elif per_night_price < 400:
            categories["upscale"]["hotels"].append(hotel_with_per_night)
        else:
            categories["luxury"]["hotels"].append(hotel_with_per_night)
    
    return categories

def list_hotels(dest_id: str, checkin: str, checkout: str,
                adults: int = 1, limit: int = 20) -> list[dict]:
    """
    Search for hotels using the correct API parameters.
    Increased default limit to get more options for filtering.
    """
    url = f"https://{RAPIDAPI_HOST_HOTEL}/api/v1/hotels/searchHotels"
    
    params = {
        "dest_id": dest_id,
        "search_type": "city",
        "arrival_date": checkin,
        "departure_date": checkout,
        "adults_number": adults,
        "room_number": 1,
        "locale": "en-us",
        "currency": "USD",
        "order_by": "popularity"
    }
    
    print(f"🧪 Searching for hotels (limit: {limit})...")
    print(f"   📝 Parameters: {list(params.keys())}")
    
    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=15)
        print(f"   📊 Status Code: {resp.status_code}")
        
        if resp.status_code == 200:
            try:
                data = resp.json()
                print(f"   🔍 API Response Status: {data.get('status')}")
                
                if data.get("status"):
                    data_obj = data.get("data", {})
                    hotel_results = data_obj.get("hotels", [])
                    
                    if hotel_results:
                        print(f"   ✅ Found {len(hotel_results)} hotels!")
                        return parse_hotels(hotel_results, limit)
                    else:
                        print(f"   ❌ No hotels in response.")
                        return []
                else:
                    print(f"   ❌ API error: {data.get('message')}")
                    return []
                    
            except Exception as e:
                print(f"   ❌ JSON parse error: {e}")
                return []
                
        else:
            print(f"   ❌ HTTP {resp.status_code}: {resp.text[:200]}...")
            return []
            
    except requests.exceptions.RequestException as e:
        print(f"   ❌ Request failed: {e}")
        return []

def parse_hotels(hotel_results: list, limit: int) -> list[dict]:
    """Parse hotel data from API response with improved field handling"""
    hotels = []
    
    print(f"🔍 Parsing {len(hotel_results)} hotel results...")
    
    for i, h in enumerate(hotel_results[:limit]):
        try:
            # Handle hotel name
            name = "Unknown Hotel"
            
            if 'accessibilityLabel' in h and h['accessibilityLabel']:
                label_lines = h['accessibilityLabel'].split('\n')
                if label_lines:
                    name = label_lines[0].strip()
            elif 'property' in h and isinstance(h['property'], dict):
                prop = h['property']
                name = prop.get('name', 'Unknown Hotel')
            
            # Handle address
            address = "Address not available"
            
            if 'accessibilityLabel' in h and h['accessibilityLabel']:
                label_text = h['accessibilityLabel']
                if 'km from centre' in label_text:
                    lines = label_text.split('\n')
                    for line in lines:
                        if 'km from centre' in line:
                            address = line.strip()
                            break
            
            # Handle price
            price = "Price not available"
            
            if 'accessibilityLabel' in h and h['accessibilityLabel']:
                label_text = h['accessibilityLabel']
                price_match = re.search(r'(\d+)\s*USD', label_text)
                if price_match:
                    price = f"${price_match.group(1)} USD"
            
            # Get hotel ID
            hotel_id = h.get("hotel_id", "N/A")
            
            hotels.append({
                "name": name,
                "address": address,
                "price": price,
                "hotel_id": hotel_id
            })
            
        except Exception as e:
            print(f"   ❌ Error parsing hotel {i+1}: {e}")
            continue
    
    return hotels

def get_budget_input():
    """Get budget preferences from user"""
    print("\n💰 Budget Filter Options:")
    print("1. Set minimum and maximum budget")
    print("2. Set maximum budget only")
    print("3. Set minimum budget only")
    print("4. View hotels by budget categories")
    print("5. No budget filter")
    
    choice = input("Choose an option (1-5): ").strip()
    
    min_budget = None
    max_budget = None
    
    if choice == "1":
        try:
            min_budget = float(input("Enter minimum budget per night (USD): $"))
            max_budget = float(input("Enter maximum budget per night (USD): $"))
            if min_budget > max_budget:
                print("⚠️ Minimum budget is higher than maximum. Swapping values.")
                min_budget, max_budget = max_budget, min_budget
        except ValueError:
            print("❌ Invalid budget values. Using no filter.")
            
    elif choice == "2":
        try:
            max_budget = float(input("Enter maximum budget per night (USD): $"))
        except ValueError:
            print("❌ Invalid budget value. Using no filter.")
            
    elif choice == "3":
        try:
            min_budget = float(input("Enter minimum budget per night (USD): $"))
        except ValueError:
            print("❌ Invalid budget value. Using no filter.")
    
    elif choice == "4":
        return "categories"
    
    return min_budget, max_budget

def display_hotels_by_categories(categories: dict):
    """Display hotels organized by budget categories"""
    print("\n🏨 Hotels by Budget Categories:")
    print("=" * 80)
    
    for category, data in categories.items():
        hotels = data["hotels"]
        if hotels:
            print(f"\n💰 {data['range'].upper()} ({len(hotels)} hotels)")
            print("-" * 60)
            
            for idx, hotel in enumerate(hotels, 1):
                print(f"{idx}. {hotel['name']}")
                print(f"    📍 {hotel['address']}")
                print(f"    💰 {hotel.get('per_night_price', 'N/A')} ({hotel.get('total_price', hotel['price'])} total)")
                if hotel['hotel_id'] != "N/A":
                    print(f"    🏨 Hotel ID: {hotel['hotel_id']}")
                print()
        else:
            print(f"\n💰 {data['range'].upper()}: No hotels found")

def display_filtered_hotels(hotels: list[dict], city: str):
    """Display filtered hotels"""
    if not hotels:
        print("\n❌ No hotels found matching your budget criteria.")
        print("💡 Try adjusting your budget range or removing filters.")
        return
    
    print(f"\n🏨 Top {len(hotels)} hotels in {city} (within budget):")
    print("=" * 80)
    
    for idx, h in enumerate(hotels, 1):
        print(f"{idx}. {h['name']}")
        print(f"    📍 {h['address']}")
        print(f"    💰 {h['price']}")
        if h['hotel_id'] != "N/A":
            print(f"    🏨 Hotel ID: {h['hotel_id']}")
        print("-" * 60)

def get_search_input():
    """Get search input with better guidance"""
    print("🚀 Hotel Search with Budget Filtering")
    print("=" * 50)
    print("💡 Tips for better search results:")
    print("   • Be specific: 'Goa India' instead of just 'Goa'")
    print("   • Include country: 'Paris France', 'London UK'")
    print("   • Use full city names: 'New York City USA'")
    print()
    
    city = input("🌍 Enter city/destination (be specific): ").strip()
    checkin = input("📅 Check‑in date (YYYY‑MM‑DD): ").strip()
    checkout = input("📅 Check‑out date (YYYY‑MM‑DD): ").strip()
    
    return city, checkin, checkout

if __name__ == "__main__":
    try:
        # Get search input with better guidance
        city, checkin, checkout = get_search_input()
        
        # Search for destination with user selection
        dest_id = search_destination(city)
        print(f"\n✅ Using destination ID: {dest_id}")
        
        # Get hotels (increased limit for better filtering options)
        hotels = list_hotels(dest_id, checkin, checkout, limit=20)
        
        if not hotels:
            print("\n❌ No hotels found for the specified dates and destination.")
            print("💡 Try different dates or search for a different destination.")
            exit()
        
        print(f"\n📊 Found {len(hotels)} hotels total")
        
        # Get budget preferences
        budget_choice = get_budget_input()
        
        if budget_choice == "categories":
            # Show hotels by categories
            categories = categorize_hotels_by_budget(hotels, checkin, checkout)
            display_hotels_by_categories(categories)
            
        else:
            # Apply budget filter
            min_budget, max_budget = budget_choice
            filtered_hotels = filter_hotels_by_budget(hotels, min_budget, max_budget, checkin, checkout)
            display_filtered_hotels(filtered_hotels, city)
            
            # Show budget categories as well
            if filtered_hotels:
                show_categories = input("\n🏷️ Would you also like to see hotels by budget categories? (y/n): ").strip().lower()
                if show_categories in ['y', 'yes']:
                    categories = categorize_hotels_by_budget(filtered_hotels, checkin, checkout)
                    display_hotels_by_categories(categories)
                    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()