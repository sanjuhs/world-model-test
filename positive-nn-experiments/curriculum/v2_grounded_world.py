"""Concrete descriptions, actions and location problems. Only virtual scenes are generated."""
from .objects import inventory
from .pairs import NAMES

TRAIN = (
    "features uses two_views room objects_next_to pattern animal_home tell_apart illustration",
    "try_it find_tool observe effect_sequence relocate room_jobs match_color animal_behaviour position",
    "before_after containers borrowed order_lesson lost_found tool_clues different_paths animal_clues nested",
    "exchange trace_moves three_tools last_seen handoff route return_trip same_place packing_list"
)
VAL = (
    "label_pair habitat_visit shelf_end",
    "job_list photo_change two_corners",
    "nested_search compare_records rearrange",
    "missing_name delivery_route unpack"
)
CARDS = {r["noun"]: r for r in inventory()}
# Coherent settings. All loose items in a setting can sit on each named surface.
ROOMS = [
    ("art room", "paintbrush,crayon,marker,stencil,paint tube,glue stick,pencil,sponge,paper star", "art table,low shelf,desk,wooden stool"),
    ("classroom", "pencil,eraser,notebook,book,pen,ruler,index card,folder,stamp", "desk,bookcase,reading table,chair"),
    ("playroom", "ball,puppet,doll,toy car,teddy bear,block,marble,toy train,toy boat", "play mat,low shelf,rug,bench"),
    ("bakery", "rolling pin,whisk,apron,bun,loaf of bread,spatula,bowl,bag of flour", "counter,kitchen table,steel shelf,worktop"),
    ("kitchen", "spoon,fork,cup,bowl,plate,jar,whisk,mug,spatula,bottle,napkin", "counter,dinner table,tray,wooden shelf"),
    ("fruit shop", "apple,pear,orange,banana,lemon,peach,melon,mango,plum", "front counter,fruit stand,back shelf,low table"),
    ("farm shop", "carrot,beet,onion,potato,tomato,turnip,pepper,cucumber,cabbage", "stall,front table,display shelf,back counter"),
    ("library", "book,bookmark,magazine,map,notebook,pencil,postcard,comic book", "desk,reading table,low shelf,window seat"),
    ("music room", "drumstick,maraca,flute,tambourine,harmonica,songbook,triangle,recorder", "piano bench,low shelf,stage,music table"),
    ("bedroom", "pillow,blanket,sheet,pillowcase,shirt,sock,slipper,hat,dress", "bed,low shelf,armchair,bench"),
    ("laundry room", "shirt,sock,towel,sweater,mitten,apron,dress,washcloth,scarf", "folding table,bench,top shelf,counter"),
    ("garden shed", "flowerpot,watering can,packet of seeds,trowel,garden glove,brush,small rake", "bench,worktable,low shelf,wooden crate"),
    ("sewing room", "button,spool of thread,patch,thimble,strip of cloth,ribbon,piece of felt", "table,stool,windowsill,low shelf"),
    ("bathroom", "comb,soap dish,brush,washcloth,toothbrush,bar of soap,small towel", "counter,low shelf,stool,windowsill"),
    ("beach hut", "shell,pebble,beach ball,sun hat,towel,sandal,sand shovel", "bench,deck chair,wooden table,porch"),
    ("workshop", "ruler,wooden block,brush,roll of tape,screwdriver,sandpaper pad,bolt", "workbench,stool,low shelf,crate"),
    ("sports hall", "tennis ball,whistle,jump rope,glove,cap,water bottle,towel", "bench,mat,low shelf,folding table"),
    ("post office", "stamp,postcard,envelope,letter,pen,parcel,address label", "counter,sorting table,desk,low shelf"),
]
ROOMS = [(loc,things.split(","),surfaces.split(",")) for loc,things,surfaces in ROOMS]
# Each relation is a possible observation in the given habitat.
HABITATS = {
    "pond": [("frog","jumps off a rock"),("duck","dips its head under the water"),
             ("dragonfly","hovers over the reeds"),("turtle","rests on a log"),
             ("fish","swims under a leaf"),("snail","creeps along a stem")],
    "garden": [("bee","lands on a flower"),("butterfly","opens its wings"),
               ("worm","slips into the soil"),("ladybug","climbs a stem"),
               ("sparrow","picks up a seed"),("ant","carries a crumb")],
    "farm": [("hen","scratches the ground"),("horse","flicks its tail"),
             ("cow","chews some grass"),("pig","rolls in the mud"),
             ("goat","pulls at a leaf"),("sheep","walks toward the barn")],
    "forest": [("squirrel","runs up a tree"),("deer","steps over a branch"),
               ("woodpecker","taps a tree trunk"),("mouse","hides under a root"),
               ("rabbit","hops into a bush"),("fox","sniffs the ground")],
    "beach": [("crab","scurries sideways"),("gull","lands on the sand"),
              ("seal","rests on a rock"),("pelican","dives for a fish"),
              ("heron","stands in the shallow water")],
    "meadow": [("rabbit","nibbles some grass"),("cricket","jumps over a leaf"),
               ("butterfly","rests on a flower"),("bee","flies between flowers"),
               ("mouse","peeks out of a hole"),("bird","picks up a twig")],
}
POCKET = "marble button coin bead shell pebble stamp ring key seed charm clip magnet bell token badge".split()
COLORS = "red yellow blue green pink purple white brown black silver gold gray".split()
LANDMARKS = "park,school,library,bakery,fountain,bridge,pond,market,station,tower,playground,museum,garden,post office,bookshop,flower shop".split(",")
SCENERY = "cloud,star,dot,wave,triangle,heart,leaf,moon,sun,fish,bird,flower,tree,house,boat,flag,shell,diamond,spiral".split(",")
TIMES = ["Just after breakfast","On Monday","One afternoon","Before lunch","This morning",
         "On a rainy day","After school","On Saturday","In the morning","At noon"]
# Limit the paired profiles to related objects from the same broad domain.
GROUPS = [list(CARDS.values())[i:j] for i,j in ((0,10),(10,25),(25,34),(34,40),(40,50),
                                               (50,62),(62,70),(70,80),(80,89),(89,100))]
CONTAINERS = ["pouch","tin","envelope","cloth bag","paper bag","box"]


def article(x):
    return ("an " if x[0] in "aeiou" else "a ") + x


def cap(s):
    return s[0].upper()+s[1:]


def generate(rng, task, split):
    pick, sample = rng.choice, rng.sample
    def choose(*items):
        return pick(items)
    def order(*items):
        return " ".join(sample(items,len(items)))
    a,b,c = sample(NAMES[split],3)
    col,other,third = sample(COLORS,3)
    x,y,z = sample(POCKET,3)
    p = pick(CONTAINERS)
    plural = {'pouch':'pouches','box':'boxes'}.get(p,p+'s')
    room,items,surfaces = pick(ROOMS)
    j,k,l = sample(items,3)
    s,t,u = sample(surfaces,3)
    street = sample(LANDMARKS,5)
    start,via,end,stop,last = street
    one,two,three = sample(pick(GROUPS),3)
    while len({d["use"] for d in (one,two,three)}) != 3 or one["part"] == two["part"]:
        one,two,three = sample(pick(GROUPS),3)
    n,m,w = [d["noun"] for d in (one,two,three)]
    feature,detail = one["part"],two["part"]
    use,job = one["use"],two["use"]
    action,outcome = one["change"],one["result"]
    habitat = pick(list(HABITATS))
    (bird,moves),(animal,does),(critter,goes) = sample(HABITATS[habitat],3)
    when = pick(TIMES)
    first,second,third_mark = sample(SCENERY,3)
    tag = article(first)
    loc = choose(f"In the {room}",f"Inside the {room}",f"Near the back of the {room}")
    if task == "features":
        f1 = choose(f"The {n} has {feature}.",f"Look closely at the {n}. You can see {feature}.",
                    f"I see {feature} on the {n}.")
        f2 = choose(f"The {m} has {detail}.",f"I can also see the {m} with {detail}.",
                    f"Beside the picture of the {n} is a picture of the {m}. It has {detail}.")
        if "picture" in f2:
            return f"In my picture book, the {n} has {feature}. {f2}"
        return choose(f"{f1} {f2}"," ".join([f1,f2,f"Which one has {feature}? The {n}."]),
                      f"{f1} {f2} Which one has {detail}? The {m}.")
    if task == "uses":
        return choose(f"I can use the {n} to {use}. I use the {m} to {job}.",
                      f"What can I do with the {m}? I can {job}. With the {n}, I can {use}.",
                      f"I have two pictures in my book. One shows how to {use} with the {n}. The other shows how to {job} with the {m}.",
                      f"The {n} is {one['kind']}. I can use it to {use}. The {m} is {two['kind']}. I can use it to {job}.")
    if task == "two_views":
        return choose(f"Two pages show the {n} and the {m}. {one['related']}. {two['related']}.",
                      f"{cap(article(n))} is {one['kind']}. {one['related']}. {cap(article(m))} is {two['kind']}. {two['related']}.",
                      f"I draw the {n} with {feature} and the {m} with {detail}. {one['related']}.")
    if task == "room":
        return choose(f"{loc}, there is {article(j)} on the {s}. {cap(article(k))} sits on the {t}. {cap(article(l))} rests on the {u}.",
                      f"{a} looks around the {room}. On the {s} are {article(j)} and {article(k)}. The {l} is on the {t}.",
                      f"Where is the {j} in the {room}? It is on the {s}, next to the {k}. The {l} is on the {t}.")
    if task == "objects_next_to":
        return choose(f"{loc}, {a} sets the {j} next to the {k} on the {s}. Both are on the {s}.",
                      f"The {j} and the {k} lie side by side on the {s} in the {room}. What is next to the {j}? The {k}.",
                      f"We are in the {room}. {a} puts the {j} on the {s}. Then {b} places the {k} beside it.")
    if task == "pattern":
        return choose(f"{a} draws {article(col+' '+first)} above {article(other+' '+second)}. The {first} is higher on the page.",
                      f"I see {article(col+' '+first)}. Below it I see {article(other+' '+second)}. Which color is the {second}? It is {other}.",
                      f"At the top of the page is {article(col+' '+first)}. At the bottom is {article(other+' '+second)}. The {first} is above the {second}.")
    if task == "animal_home":
        return choose(f"At the {habitat}, {article(bird)} {moves}. Nearby, {article(animal)} {does}.",
                      f"{cap(article(animal))} {does} at the {habitat}. Look over there! {cap(article(bird))} {moves}.",
                      f"Here is a picture of a {habitat}. {cap(article(bird))} {moves}. {cap(article(animal))} {does}. {cap(article(critter))} {goes}.")
    if task == "tell_apart":
        return choose(f"Two {plural} are on a table. The {col} one holds a {x}. The {other} one holds a {y}. What is in the {col} one? The {x}.",
                      f"The {col} {p} holds a {x}, and the {other} {p} holds a {y}. The {y} is in the {other} {p}.",
                      f"{a} looks in the {col} {p} and finds a {x}. {b} opens the {other} {p} and finds a {y}.")
    if task == "illustration":
        return choose(f"I draw {tag} beside {article(second)}. I color the {first} {col} and the {second} {other}.",
                      f"On a {col} card, {a} draws {tag} and {article(second)}. The {first} is {other}. The {second} is {third}.",
                      f"There are two pictures on my {third} flag. One is {article(col+' '+first)}. The other is {article(other+' '+second)}.")
    if task == "try_it":
        return choose(f"My first page shows {article(n)}. {action}. {outcome}. My next page shows {article(m)}. {two['change']}. {two['result']}.",
                      f"First, look at the {n}. {action}. {outcome}. Here is another example with the {m}. {two['change']}. {two['result']}.")
    if task == "find_tool":
        return choose(f"The two cards show {article(n)} and {article(m)}. I use the {n} to {use} and the {m} to {job}. Which picture goes with the words \"{job}\"? The {m}.",
                      f"I use the {m} to {job}. I can also use the {n} to {use}. What do I use to {use}? I use the {n}.",
                      f"Can you match these jobs to pictures? Put the words \"{use}\" under the {n}. Write \"{job}\" under the {m}.")
    if task == "observe":
        return choose(f"{when}, I visit the {habitat}. {cap(article(bird))} {moves}. {cap(article(animal))} {does}. Which animal {moves}? The {bird}.",
                      f"Two things happen at the {habitat}. First, {article(bird)} {moves}. Then {article(animal)} {does}. Which happens first? The {bird} {moves}.")
    if task == "effect_sequence":
        lines = order(f"The {col} card shows {article(n)}.",f"The {other} card shows {article(m)}.")
        return choose(f"{lines} The back of the {col} card says, \"{action}. {outcome}.\" Which object is this note about? The {n}.",
                      f"{lines} I read the note about the {n}. \"{action}. {outcome}.\" What color is this card? It is {col}.")
    if task == "relocate":
        return choose(f"{loc}, the {j} is on the {s} beside the {k}. {a} takes the {j} to the {t}. The {k} stays on the {s}.",
                      f"{a} takes the {j} off the {s} in the {room} and puts it on the {t}. Where should {b} look for the {j} now? On the {t}.",
                      f"The {room} has {article(s)} and {article(t)}. {a} moves the {j} from the {t} to the {s}. The {j} is now on the {s}.")
    if task == "room_jobs":
        return choose(f"{a} and {b} tidy the {room}. {a} puts the {j} and the {k} on the {s}. {b} puts the {l} on the {t}. Who moved the {k}? {a} did.",
                      f"In the {room}, {a} carries the {j} to the {s}. {b} takes the {k} to the {t}. What did {b} carry? The {k}.")
    if task == "match_color":
        pair = order(f"I draw {tag} on the {col} {p}.",f"I draw {article(second)} on the {other} {p}.")
        return choose(f"{pair} The {x} goes in the {p} with the {first}. Which color did I pick for the {x}? {cap(col)}.",
                      f"{pair} {a} slides the {x} into the {other} {p}. What picture marks the place to find the {x}? The {second}.")
    if task == "animal_behaviour":
        return choose(f"{when}, {a} draws a scene at the {habitat}. {cap(article(bird))} {moves} and {article(animal)} {does}. {a} adds {article(critter)} to the drawing. It {goes}.",
                      f"Near the {habitat}, {article(animal)} {does}. {cap(article(bird))} {moves} while {article(critter)} {goes}. What is the {bird} doing in this scene? It {moves}.")
    if task == "position":
        return choose(f"On the {s} in the {room}, {a} makes a row. From left to right, the row holds the {j}, the {k} and the {l}. The {k} is in the middle.",
                      f"Three things sit in a row on the {s}. The {j} is left of the {k}. The {l} is right of the {k}. What lies between the {j} and the {l}? The {k}.")
    if task == "before_after":
        lines = order(f"{a} leaves a note about the {n}.",f"{b} writes about the {m}.")
        return choose(f"{lines} One note reads, \"{action}. {outcome}.\" Who wrote that note? {a} wrote it about the {n}.",
                      f"{lines} I open the note signed by {b}. It says, \"{two['change']}. {two['result']}.\" This is the note about the {m}.")
    if task == "containers":
        lines = order(f"The {x} is in the {col} {p}.",f"The {y} is in the {other} {p}.")
        return choose(f"{lines} {a} takes the {x} out and puts it with the {y}. Which {p} holds both items now? The {other} one.",
                      f"{lines} {a} moves the {y} into the {col} {p}. The {x} stays put. Now the {col} {p} holds the {x} and the {y}.")
    if task == "borrowed":
        return choose(f"In the {room}, {a} has the {j} and {b} owns the {k}. {c} borrows the {k} from {b}. Who has it now? {c} has it, but it still belongs to {b}.",
                      f"{a} owns the {j} on the {s} in the {room}. {b} borrows it and passes it to {c}. Who owns the {j}? It still belongs to {a}.")
    if task == "order_lesson":
        return choose(f"I draw {tag} on the left of my page and {article(second)} on the right. Then I add {article(third_mark)} between them. Reading from the right, the order is {second}, {third_mark}, {first}.",
                      f"The {col} page shows three pictures in a column. From the top I see {tag}, {article(second)} and {article(third_mark)}. What comes just above the {third_mark}? The {second}.")
    if task == "lost_found":
        return choose(f"The {j} belongs to {a}. {b} finds it near the {s} in the {room} and puts it beside the {k} on the {t}. Where should {a} look? Beside the {k} on the {t}.",
                      f"{a} searches the {room} for the {k}. It used to sit on the {s}. {b} moved it to the {t} and put the {j} in its old place. What is on the {s} now? The {j}.")
    if task == "tool_clues":
        return choose(f"The {col} page in my book shows the {n} with {feature}. On the {other} page is the {m} with {detail}. I need to {use}. I turn to the {col} page to see how to use the {n}.",
                      f"My two drawings show {article(m)} and {article(n)}. Which one has {feature} and helps me {use}? The {n}. The {m} has {detail} and helps me {job}.")
    if task == "different_paths":
        lines = order(f"{a} walks from the {start} to the {via}.",f"{b} leaves the {start} and goes to the {end}.")
        return choose(f"{lines} They both walk on to the {stop}. Who stopped at the {via} on this trip? {a} did.",
                      f"{lines} {a} heads back to the {start} while {b} stays put. Where is each person now? {a} is at the {start} and {b} is at the {end}.")
    if task == "animal_clues":
        return choose(f"{when}, {a} keeps a diary at the {habitat}. The first entry reads, \"{cap(article(bird))} {moves}.\" The next reads, \"{cap(article(animal))} {does}.\" The last reads, \"{cap(article(critter))} {goes}.\" Which animal appears in the middle entry? The {animal}.",
                      f"Three pictures show the {habitat}. In the {col} frame, {article(animal)} {does}. In the {other} frame, {article(bird)} {moves}. In the {third} frame, {article(critter)} {goes}. Which frame shows the {bird}? The {other} frame.")
    if task == "nested":
        return choose(f"{a} tucks the {x} in a {col} {p} and the {y} in a {other} {p}. The {col} {p} goes into a backpack. The {other} one goes into a basket. The {x} goes along in the backpack.",
                      f"The {x} is in a {col} {p}. The {p} is inside a basket on the {s} in the {room}. {a} carries the whole basket to the {t}. Where is the {x}? It is still in the {p}, now on the {t}.")
    if task == "exchange":
        return choose(f"{a}, {b} and {c} start with a {x}, a {y} and a {z}, in that order. {a} trades with {b}. Then {b} trades with {c}. Who has the {x}? It went from {a} to {b} to {c}.",
                      f"{a} has a {col} {p} with a {x} inside. {b} has a {other} {p} holding a {y}. They trade without opening them. To get the {x} now, I need to ask {b} for the {col} {p}.")
    if task == "trace_moves":
        return choose(f"{loc}, {a} puts the {j} beside the {k} on the {s}. {b} moves both to the {t}. Finally {c} takes just the {k} to the {u}. Where did the two items end up? The {j} is on the {t} and the {k} is on the {u}.",
                      f"First the {j} and the {k} are on the {s}. Next the {j} goes to the {t}. Finally {a} puts the {k} beside it. If {a} had skipped the last move, the {k} would still be on the {s}.")
    if task == "three_tools":
        labels = order(*(f"The {color} card shows {article(obj)}." for color,obj in [(col,n),(other,m),(third,w)]))
        return choose(f"{labels} To show how to {use}, I choose the {col} card. To show how to {job}, I choose the {other} one.",
                      f"{labels} I want a picture of something with {feature} that I can use to {use}. Which card fits both clues? The {col} card with the {n}.")
    if task == "last_seen":
        return choose(f"In the {room}, {a} puts the {j} on the {s} and leaves. While {a} is away, {b} moves it to the {t}. Nobody tells {a}. The last place {a} saw the {j} was the {s}. Its actual place now is the {t}.",
                      f"{a} sees {b} move the {j} from the {s} to the {t}. Then {a} looks away. {c} carries the {j} to the {u} without a sound. Where did {a} last see it? On the {t}.")
    if task == "handoff":
        return choose(f"{a} labels a {col} {p} with {tag} and slips a {x} inside. {b} takes it to the {via} and hands it to {c}. Which mark should {c} look for to find the {x}? The {first} on the {col} {p}.",
                      f"At the {start}, {a} hands {b} a {col} {p} holding a {x}. At the {via}, {b} takes out the {x} and gives the empty {p} to {c}. Who has each item? {b} has the {x}. {c} has the {p}.")
    if task == "route":
        return choose(f"The bus stops at the {start}, the {via}, the {end}, the {stop} and the {last}, in order. {a} gets on at the {via} and off at the {stop}. The only stop strictly between those two is the {end}.",
                      f"From the {start}, {a} walks past the {via}, then the {end}, and stops at the {stop}. What if the path is closed just after the {via}? Without a detour, {a} can reach the {via} but cannot get to the {end}.")
    if task == "return_trip":
        return choose(f"From the {start}, {a} walks to the {via}, then the {end} and finally the {stop}. {b} follows the same path in reverse. After leaving the {stop}, {b} reaches the {end} first and the {via} next.",
                      f"{a} and {b} walk from the {start} through the {via} to the {end}. {a} takes the same path home. {b} goes back by a shortcut that skips the {via}. Which place does only {a} pass on the way back? The {via}.")
    if task == "same_place":
        return choose(f"{a} waits at the {start}. {b} and {c} are at the {via}. {a} walks over to join them before {b} leaves for the {end}. Who is still at the {via}? {a} and {c} are there together.",
                      f"{a} and {b} visit the {via}. {c} waits at the {end}. Then {a} joins {c} and {b} walks to the {stop}. Which two are together? {a} and {c}, at the {end}.")
    if task == "packing_list":
        items = order(f"The {j} belongs on the {s}.",f"The {k} goes on the {t}.",f"The {l} belongs on the {u}.")
        return choose(f"The {room} has a new sorting rule. {items} {a} has put away only the {j} and the {l}. What is left to do? Put the {k} on the {t}.",
                      f"In the {room}, {b} checks the list. {items} The {k} is on the {u} and the {l} is on the {t}. Trading their places will put both where they belong.")
    # The following tasks use different question structures and inference targets.
    if task == "label_pair":
        return f"My labels have come loose. The picture with {feature} shows the {n}. The one with {detail} shows the {m}. Under which picture should I put the word \"{m}\"? Under the one with {detail}."
    if task == "habitat_visit":
        return f"Who can we see at the {habitat}? {cap(article(bird))} {moves}, {article(animal)} {does} and {article(critter)} {goes}."
    if task == "shelf_end":
        return f"Three things are lined up on the {s} in the {room}. I start at the {j}, pass the {k} and reach the {l}. What did I pass? The {k}."
    if task == "job_list":
        return f"My list says to {use} first and {job} next. I have pictures of the {m} and the {n}. I put the picture of the {n} first, followed by the picture of the {m}."
    if task == "photo_change":
        return f"Our photo album has a {col} page about the {m} and a {other} page about the {n}. A caption says, \"{action}. {outcome}.\" It goes on the {other} page."
    if task == "two_corners":
        return f"The {j} and the {k} are in one corner of the {room}. The {l} is in the opposite corner. Which object is alone in its corner? The {l}."
    if task == "nested_search":
        return f"The {x} and the {y} were in the same {p}. I took out only the {x} before putting the {p} in my {col} bag. Which item went into the bag with the {p}? The {y}."
    if task == "compare_records":
        return f"{a} writes, \"{cap(article(animal))} {does}.\" {b} writes, \"{cap(article(bird))} {moves}.\" Both are at the {habitat}. Did they write about the same animal? No. One wrote about the {animal} and the other about the {bird}."
    if task == "rearrange":
        return f"At first, the {j} on the {s} is to the left of the {k}. {a} moves it to the right of the {k} without touching the {k}. Which item changed sides? The {j}."
    if task == "missing_name":
        return f"{a}, {b} and {c} each drew one picture. The pictures show {tag}, {article(second)} and {article(third_mark)}. {b} drew the {second}. {c} drew the {first}. Who drew the {third_mark}? It must have been {a}."
    if task == "delivery_route":
        return f"A driver follows a route from the {start} past the {via} to the {end}. On the way back the driver skips the {via} and goes through the {stop} instead. Which place is visited only on the way back? The {stop}."
    if task == "unpack":
        return f"I put the {x} in the {col} {p} and the {y} in the {other} one. The two go in my backpack. I take out the {other} {p} and leave it on the {s}. Which item is still in the backpack? The {x}."
    raise ValueError(task)
