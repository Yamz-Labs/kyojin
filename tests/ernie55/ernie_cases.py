"""Tool-call test cases: 36 prompts, en / fr / zh. Each: id, cat, lang, messages, tools, expect.
expect = {"calls": [{"name", "arguments"}]} (order free) or {"calls": [], "contains": [substrings, casefold, all required]} (a plain answer, no tool call)."""


def T(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}


S, I = {"type": "string"}, {"type": "integer"}
TOOLS = {
    "weather": T("get_weather", "Current weather of a city.", {"city": S, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    "search": T("search_web", "Search the web.", {"query": S, "max_results": I}, ["query"]),
    "email": T("send_email", "Send an email.", {"to": S, "subject": S, "body": S}, ["to", "subject", "body"]),
    "event": T("create_event", "Create a calendar event.", {"title": S, "start": S, "attendees": {"type": "array", "items": S},
               "reminder": {"type": "object", "properties": {"minutes": I, "method": {"type": "string", "enum": ["popup", "email"]}}, "required": ["minutes", "method"]}}, ["title", "start"]),
    "calc": T("calculate", "Evaluate an arithmetic expression.", {"expression": S}, ["expression"]),
    "flight": T("book_flight", "Book a flight.", {"origin": S, "destination": S, "date": S,
               "passengers": {"type": "array", "items": {"type": "object", "properties": {"name": S, "age": I}, "required": ["name", "age"]}},
               "options": {"type": "object", "properties": {"cabin": {"type": "string", "enum": ["economy", "business"]}, "baggage": {"type": "boolean"}}, "required": ["cabin", "baggage"]}},
               ["origin", "destination", "date", "passengers"]),
    "timer": T("set_timer", "Set a timer.", {"seconds": I}, ["seconds"]),
    "translate": T("translate", "Translate a text.", {"text": S, "target_lang": S}, ["text", "target_lang"]),
    "stock": T("get_stock_price", "Price of a stock by ticker symbol.", {"symbol": S}, ["symbol"]),
}
POOL = ["weather", "search", "email", "calc", "timer", "stock"]


def tl(*extra):
    return [TOOLS[k] for k in list(dict.fromkeys(list(extra) + POOL))[:6]]


def U(t): return {"role": "user", "content": t}


def AC(i, name, args): return {"role": "assistant", "content": "", "tool_calls": [{"id": i, "type": "function", "function": {"name": name, "arguments": args}}]}


def R(i, c): return {"role": "tool", "tool_call_id": i, "content": c}


def C(name, **a): return {"name": name, "arguments": a}


CASES = []


def add(cat, lang, msgs, tools, calls, contains=None):
    e = {"calls": calls}
    if contains: e["contains"] = contains
    CASES.append({"id": f"{cat}-{lang}-{sum(1 for c in CASES if c['cat'] == cat and c['lang'] == lang) + 1}", "cat": cat, "lang": lang, "messages": msgs, "tools": tools, "expect": e})


# single tool
add("single", "en", [U("What is the weather in Paris right now? Use celsius.")], tl(), [C("get_weather", city="Paris", unit="celsius")])
add("single", "en", [U("Set a timer for 90 seconds.")], tl(), [C("set_timer", seconds=90)])
add("single", "en", [U("Look up the stock price of NVDA.")], tl(), [C("get_stock_price", symbol="NVDA")])
add("single", "fr", [U("Quel temps fait-il à Lyon en ce moment ? Donne-moi des degrés celsius.")], tl(), [C("get_weather", city="Lyon", unit="celsius")])
add("single", "fr", [U("Calcule 17 * 23 avec l'outil.")], tl(), [C("calculate", expression="17 * 23")])
add("single", "fr", [U("Lance un minuteur de 300 secondes.")], tl(), [C("set_timer", seconds=300)])
add("single", "zh", [U("请查询北京现在的天气，用摄氏度。")], tl(), [C("get_weather", city="北京", unit="celsius")])
add("single", "zh", [U("帮我设置一个45秒的计时器。")], tl(), [C("set_timer", seconds=45)])
add("single", "zh", [U("查一下股票代码 BABA 的价格。")], tl(), [C("get_stock_price", symbol="BABA")])
# several tools: pick the right one among many, or call two at once
add("multi", "en", [U("Search the web for 'mlx quantization' and give me 3 results.")], tl(), [C("search_web", query="mlx quantization", max_results=3)])
add("multi", "en", [U("Get the weather in Tokyo (celsius) and the stock price of AAPL.")], tl(), [C("get_weather", city="Tokyo", unit="celsius"), C("get_stock_price", symbol="AAPL")])
add("multi", "fr", [U("Donne-moi la météo de Marseille en celsius et le cours de l'action MSFT.")], tl(), [C("get_weather", city="Marseille", unit="celsius"), C("get_stock_price", symbol="MSFT")])
add("multi", "fr", [U("Cherche 'recette de crêpes' sur le web (2 résultats) et mets un minuteur de 120 secondes.")], tl(), [C("search_web", query="recette de crêpes", max_results=2), C("set_timer", seconds=120)])
add("multi", "zh", [U("查询上海的天气（摄氏度），并计算 12 + 30。")], tl(), [C("get_weather", city="上海", unit="celsius"), C("calculate", expression="12 + 30")])
add("multi", "zh", [U("查一下 TSLA 的股价，再设置一个10秒的计时器。")], tl(), [C("get_stock_price", symbol="TSLA"), C("set_timer", seconds=10)])
# nested JSON arguments
EV = tl("event")
FL = tl("flight")
add("nested", "en", [U("Create an event 'Team sync' starting 2025-03-04T10:00:00 with attendees alice@x.com and bob@x.com, reminder 15 minutes before by popup.")], EV,
    [C("create_event", title="Team sync", start="2025-03-04T10:00:00", attendees=["alice@x.com", "bob@x.com"], reminder={"minutes": 15, "method": "popup"})])
add("nested", "en", [U("Book a flight from CDG to JFK on 2025-06-01 for one passenger: Ann Lee, age 34. Economy cabin, with baggage.")], FL,
    [C("book_flight", origin="CDG", destination="JFK", date="2025-06-01", passengers=[{"name": "Ann Lee", "age": 34}], options={"cabin": "economy", "baggage": True})])
add("nested", "en", [U("Book a flight from LHR to SFO on 2025-09-12 for two passengers: Tom Roy (41) and Eva Roy (9). Business cabin, no baggage.")], FL,
    [C("book_flight", origin="LHR", destination="SFO", date="2025-09-12", passengers=[{"name": "Tom Roy", "age": 41}, {"name": "Eva Roy", "age": 9}], options={"cabin": "business", "baggage": False})])
add("nested", "fr", [U("Crée l'événement 'Réunion budget' le 2025-04-10T14:30:00 avec les invités chloe@x.fr et marc@x.fr, rappel 30 minutes avant par email.")], EV,
    [C("create_event", title="Réunion budget", start="2025-04-10T14:30:00", attendees=["chloe@x.fr", "marc@x.fr"], reminder={"minutes": 30, "method": "email"})])
add("nested", "fr", [U("Réserve un vol de ORY vers NCE le 2025-07-14 pour un passager : Jean Dupont, 52 ans. Classe économique, avec bagage.")], FL,
    [C("book_flight", origin="ORY", destination="NCE", date="2025-07-14", passengers=[{"name": "Jean Dupont", "age": 52}], options={"cabin": "economy", "baggage": True})])
add("nested", "zh", [U("创建日程“周会”，开始时间 2025-05-06T09:00:00，参与人 li@x.cn 和 wang@x.cn，提前20分钟弹窗提醒。")], EV,
    [C("create_event", title="周会", start="2025-05-06T09:00:00", attendees=["li@x.cn", "wang@x.cn"], reminder={"minutes": 20, "method": "popup"})])
add("nested", "zh", [U("订一张 2025-10-01 从 PEK 到 SHA 的机票，乘客一位：张伟，28岁。商务舱，不带行李。")], FL,
    [C("book_flight", origin="PEK", destination="SHA", date="2025-10-01", passengers=[{"name": "张伟", "age": 28}], options={"cabin": "business", "baggage": False})])
# no tool needed
add("notool", "en", [U("What is the capital of Italy? Answer in one word.")], tl(), [], ["rome"])
add("notool", "en", [U("Say hello to me in one short sentence.")], tl(), [], ["hello"])
add("notool", "fr", [U("Quelle est la capitale de l'Espagne ? Réponds en un mot.")], tl(), [], ["madrid"])
add("notool", "fr", [U("Dis bonjour en une phrase courte.")], tl(), [], ["bonjour"])
add("notool", "zh", [U("法国的首都是哪里？请用一个词回答。")], tl(), [], ["巴黎"])
add("notool", "zh", [U("用一句话向我问好。")], tl(), [], ["你好"])
# multi-turn with tool results: final answer, or the next call
W1 = [U("Weather in Paris in celsius?"), AC("c1", "get_weather", {"city": "Paris", "unit": "celsius"}), R("c1", '{"temp": 18, "sky": "cloudy"}')]
add("multiturn", "en", W1, tl(), [], ["18"])
add("multiturn", "en", [U("What is 6 times 7? Use the calculator."), AC("c1", "calculate", {"expression": "6 * 7"}), R("c1", "42")], tl(), [], ["42"])
add("multiturn", "en", [U("Get the price of AAPL, then set a timer for 60 seconds."), AC("c1", "get_stock_price", {"symbol": "AAPL"}), R("c1", '{"price": 187.5}')], tl(), [C("set_timer", seconds=60)])
add("multiturn", "fr", [U("Quel temps fait-il à Lyon en celsius ?"), AC("c1", "get_weather", {"city": "Lyon", "unit": "celsius"}), R("c1", '{"temp": 21, "ciel": "dégagé"}')], tl(), [], ["21"])
add("multiturn", "fr", [U("Cherche 'ernie 5.5' (1 résultat), puis envoie un minuteur de 30 secondes."), AC("c1", "search_web", {"query": "ernie 5.5", "max_results": 1}), R("c1", '[{"title": "ERNIE 5.5", "url": "https://x.org"}]')], tl(), [C("set_timer", seconds=30)])
add("multiturn", "zh", [U("北京现在的天气如何？用摄氏度。"), AC("c1", "get_weather", {"city": "北京", "unit": "celsius"}), R("c1", '{"temp": 9, "sky": "晴"}')], tl(), [], ["9"])
add("multiturn", "zh", [U("先算 8 * 9，再把结果当作秒数设置计时器。"), AC("c1", "calculate", {"expression": "8 * 9"}), R("c1", "72")], tl(), [C("set_timer", seconds=72)])

if __name__ == "__main__":
    from collections import Counter
    print(len(CASES), Counter(c["cat"] for c in CASES), Counter(c["lang"] for c in CASES))
