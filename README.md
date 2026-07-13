

# Travel_Planner.com 
![Travel Planner Screenshot](https://github.com/vishalgwu/Travel_Planner.com/blob/main/Screenshot%202025-08-18%20011647.png)


# AI-Powered Budget-Aware Travel Planner -- (Streamlit App)

🌍 An intelligent travel planning assistant that uses **LLMs (gemini ai 2.5 pro, open ai, Mistral and LLaMa )** + **RapidAPI** to generate  flights, and **Gooogle** **SerPiAPi** for  hotels search .***LLM's*** for the  packing lists, and budget breakdowns — all inside a clean 
Designed an async 5-agent graph that decomposes prompts, runs parallel API calls with retry logic, and synthesizes structured markdown at  1.8s end-to-end latency.
**Streamlit** app.

---

## 🚀 Features
- **Natural Language Input** → Parse travel requests like  
  *“I want to fly from Tokyo to Paris with my daughter from 2025-10-10 to 2025-10-15”*  
- **Smart Extraction**:
  - Origin & destination cities
  - Departure & return dates (supports one-way)
  - Adults, children, and party type (solo/family/friends)
  - Budget preference (**Basic**, **Advance**, **Business**)
- **Budget-Aware Searches**:
  - ✈️ Flight search (Economy, Premium Economy, Business, First)
  - 🏨 Hotel search (budget filters, nightly cost, star rating)
- **AI-Generated Add-ons**:
  - 🧳 Packing List
  - 🗓️ Day-by-Day Itinerary
  - 💰 Detailed Budget Breakdown
- **Error Handling**:
  - Detects typos in cities (*“mew york” → “New York”*)
  - Retries after API rate-limits
  - Suggestions when no results found

---

## 🛠 Tech Stack
- **Python 3.10+**
- **Streamlit**
- **OpenAI GPT-4 ,Gemini ai 2.5 pro, Open ai, Mistral and LLaMa**
- **LangChain + LangGraph**
- **RapidAPI** (Flights + Hotels)
- Libraries: `requests`, `pydantic`, `dotenv`, `dateutil`

---

## 📦 Setup

```bash
# Clone the repo
git clone https://github.com/your-username/travel_planner.git
cd Travel_Planner.com

# Create virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run python file
 python travel_final.py

# Run streamlit python file
 streamlit run str1.py
 streamlit run str2.py  

