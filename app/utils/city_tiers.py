"""Indian city tiers, used to widen a search to cities with similar pay levels.

Source: the Government of India's HRA city classification (7th Pay Commission):
"X" cities = tier 1, "Y" cities = tier 2. We also count the NCR IT hubs Noida and
Gurgaon as tier 1, because their tech salaries match Delhi's.

Lists are ordered roughly by size of the job market, so the biggest peers come first.
"""

TIER_1 = [
    "Bengaluru", "Hyderabad", "Pune", "Mumbai", "Delhi", "Chennai",
    "Gurgaon", "Noida", "Kolkata", "Ahmedabad",
]

TIER_2 = [
    "Jaipur", "Indore", "Chandigarh", "Kochi", "Coimbatore", "Nagpur", "Lucknow",
    "Bhubaneswar", "Vadodara", "Mysore", "Thiruvananthapuram", "Visakhapatnam", "Surat",
    "Bhopal", "Nashik", "Vijayawada", "Madurai", "Mangalore", "Dehradun", "Ludhiana",
    "Kanpur", "Patna", "Ranchi", "Raipur", "Rajkot", "Guwahati", "Goa", "Agra", "Varanasi",
    "Amritsar", "Jodhpur", "Gwalior", "Jabalpur", "Aurangabad", "Kolhapur", "Tiruchirappalli",
    "Salem", "Hubli", "Belgaum", "Faridabad", "Ghaziabad", "Meerut", "Jammu", "Srinagar",
]

# other spellings people type -> the name used in the lists above
ALIASES = {
    "bangalore": "Bengaluru", "gurugram": "Gurgaon", "new delhi": "Delhi", "bombay": "Mumbai",
    "madras": "Chennai", "calcutta": "Kolkata", "mysuru": "Mysore", "trivandrum": "Thiruvananthapuram",
    "cochin": "Kochi", "vizag": "Visakhapatnam", "baroda": "Vadodara", "mangaluru": "Mangalore",
    "belagavi": "Belgaum", "hubballi": "Hubli",
}


def normalise_city(location):
    """'Bangalore, Karnataka' -> 'Bengaluru'. Returns None if we don't know the city."""
    city = location.split(",")[0].strip().lower()
    city = ALIASES.get(city, city)
    for name in TIER_1 + TIER_2:
        if name.lower() == city.lower():
            return name
    return None


def peer_cities(location, how_many=3):
    """Other cities in the same tier, biggest job markets first. [] if the city isn't in our lists."""
    city = normalise_city(location)
    if city is None:
        return []
    same_tier = TIER_1 if city in TIER_1 else TIER_2
    return [c for c in same_tier if c != city][:how_many]


def tier_name(location):
    city = normalise_city(location)
    if city in TIER_1:
        return "tier 1"
    if city in TIER_2:
        return "tier 2"
    return None
