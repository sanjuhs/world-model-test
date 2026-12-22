"""Worked number, measurement and deduction problems. No model calls.

All arithmetic uses exact integers or fractions. Each numeric operation used in
a worked answer has an inverse or independent check. Splits share elementary
facts. The withheld tasks change the question structure and context.
"""
from fractions import Fraction
from math import gcd
from .pairs import NAMES

TRAIN = (
    "count_word count_on add take compare fewest one_more empty ordinal shape_rule class_rule",
    "gap unknown transfer digit bundle even_pair sequence order length seats claim",
    "array sharing leftovers buy elapsed perimeter feet halfway race pattern process",
    "portion fraction simplify area volume discount travel average overlap capacity reverse calendar"
)
VAL = (
    "twin_drawings lost_row last_place",
    "gap_fill equal_rows coin_stack",
    "round_trip unused seats_needed",
    "edging recover repackage"
)
THINGS = ("beads blocks buttons cards coins counters pebbles marbles stickers stamps shells "
          "tokens ribbons pencils crayons erasers clips bells rings keys spools badges tiles "
          "envelopes patches magnets charms balls toy_cars toy_boats paper_stars wooden_disks").split()
COLORS = "blue green pink red purple white yellow silver black gray brown gold".split()
WHERE = ["bag","tray","box","basket","tub","drawer","bin","cupboard","case","cart"]
SHAPE = "star square circle triangle heart moon leaf diamond dot flower fish bird arrow".split()
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen twenty").split()
ORDINAL = "zeroth first second third fourth fifth sixth seventh eighth ninth tenth".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
UNITS = [("cord","centimeters"),("ribbon","centimeters"),("board","centimeters"),
         ("trail","meters"),("path","meters"),("rope","meters"),("fence","meters"),
         ("route","kilometers"),("road","kilometers")]
MONEY = ["stickers","cards","stamps","buttons","ribbons","marbles","pencils","beads"]
# Colors and nouns below name the mutually exclusive categories in a puzzle.
KINDS = ["triangle","circle","square","star","heart","leaf","flower","bird","kite","dot"]


def verify(ok):
    if not ok:
        raise ArithmeticError("Invalid problem or inconsistent worked answer")


def add(x,y):
    z = x+y
    verify(z-x == y and z-y == x and min(x,y) >= 0)
    return z


def sub(x,y):
    z = x-y
    verify(z >= 0 and z+y == x and y >= 0)
    return z


def mul(x,y):
    z = x*y
    verify(x > 0 and y > 0 and divmod(z,x) == (y,0))
    return z


def share(x,y):
    q,r = divmod(x,y)
    verify(y*q+r == x and 0 <= r < y)
    return q,r


def time_of(minutes):
    h,m = divmod(minutes,60)
    return f"{h:02d}:{m:02d}"


def generate(rng, task, split):
    pick, sample, num = rng.choice, rng.sample, rng.randint
    a,b,c = sample(NAMES[split],3)
    thing = pick(THINGS).replace("_"," ")
    p,q,r = sample(WHERE,3)
    red,blue,green = sample(COLORS,3)
    mark,sign,icon = sample(SHAPE,3)
    shape,other = sample(KINDS,2)
    def choose(*lines):
        return pick(lines)
    def order(*lines):
        return " ".join(sample(lines,len(lines)))
    def count(n):
        return str(n) if n>20 or rng.random()<.52 else WORDS[n]
    lo,hi = sorted(sample(range(2,17),2))
    first,second = sample((lo,hi),2)
    total = add(first,second)
    if task == "count_word":
        k = num(2,20)
        return choose(f"{a} counts {WORDS[k]} {thing} in the {red} {p}. The number on the label is {k}.",
                      f"The {red} {p} holds {k} {thing}. How do I write that count in words? {WORDS[k].capitalize()}.",
                      f"On a {red} card I draw {k} {thing}. Under my drawing I write the word {WORDS[k]}.")
    if task == "count_on":
        k = num(2,17)
        end = add(k,3)
        return choose(f"We have {k} {thing} on the {red} tray. Count on as I add three more, one at a time. {k+1}, {k+2}, {end}.",
                      f"{a} starts at {WORDS[end]} and counts back three spaces on a {red} number line. The three numbers are {end-1}, {end-2} and {k}.",
                      f"The {red} page already has {k} {thing} drawn on it. {b} draws two more and then one more. The count goes from {k} to {k+2} to {end}.")
    if task == "add":
        left,right = count(first),count(second)
        return choose(f"{a} has {left} {red} {thing} and {right} {blue} {thing}. How many in all? {first} plus {second} is {total}.",
                      f"I move {left} {thing} from the {p} and {right} from the {q} onto an empty tray. Now there are {total} {thing} on the tray.",
                      f"Put {left} {thing} in an empty {p}. Add {right} more. Counting both groups gives {total} {thing}.")
    if task == "take":
        start = count(total)
        return choose(f"{a} has {start} {thing}. After giving {count(first)} to {b}, how many does {a} keep? {total} minus {first} leaves {second}.",
                      f"The {red} {p} holds {start} {thing}. I take {first} out. That leaves {second} in the {p}.",
                      f"Of my {start} {thing}, I put {count(first)} away in the {p}. The other {second} stay on my desk.")
    if task == "compare":
        word,limit = ("more",hi) if num(0,1) else ("fewer",lo)
        winner = red if limit == first else blue
        return choose(f"There are {count(first)} {red} {thing} and {count(second)} {blue} {thing}. Which color has {word}? The {winner} group, with {limit}.",
                      f"The {red} {p} holds {first} {thing}. The {blue} {p} holds {second}. Which {p} has {word}? The {winner} one has {limit}.")
    if task == "fewest":
        amounts = sample(range(2,18),3)
        facts = list(zip(amounts,(red,blue,green)))
        low = min(facts) if num(0,1) else max(facts)
        why = "fewest" if low[0] == min(amounts) else "most"
        clues = order(*(f"The {color} {p} holds {n} {thing}." for n,color in facts))
        return f"{clues} Which {p} has the {why} {thing}? The {low[1]} one, with {low[0]}."
    if task == "one_more":
        k = num(3,19)
        return choose(f"The {red} {p} holds {count(k)} {thing}. With one more it will hold {add(k,1)}.",
                      f"I can see {count(k)} {thing} in the {blue} {p}. If I remove one, how many will be left? {sub(k,1)}.",
                      f"{a} has {k} {thing}. {b} has one fewer and {c} has one more than {a}. That gives {b} {k-1} and {c} {k+1}.")
    if task == "empty":
        k = num(2,19)
        return choose(f"The {red} {p} is empty. The {blue} {p} holds {k} {thing}. Together the two hold {k}, since zero plus {k} is {add(0,k)}.",
                      f"I take all {k} {thing} out of the {red} {p}. There are no {thing} left inside. {k} minus {k} is {sub(k,k)}.")
    if task == "ordinal":
        k = num(2,9)
        return choose(f"In a line of ten cards, the {ORDINAL[k]} card shows a {red} {shape}. The very next one shows a {blue} {other}. Which card shows the {other}? The {ORDINAL[k+1]} card.",
                      f"The {red} card is {ORDINAL[k]} from the left. It has a {shape} on it. Counting the cards to its left gives {sub(k,1)}.")
    if task == "shape_rule":
        repeats = num(2,5)
        pair = (mark,sign) if num(0,1) else (sign,mark)
        line = list(pair)*repeats
        if num(0,1):
            line.pop()
        answer = pair[len(line)%2]
        verify(answer==line[-2] and answer!=line[-1])
        return f"On the {red} strip I repeat two pictures in turn. The row reads {', '.join(line)}. What comes next? The {answer}."
    if task == "class_rule":
        rule = pick(("color","shape"))
        value = red if rule=="color" else shape
        return choose(f"Give me every card with a {red} {shape}. One card shows a {red} {shape} and one shows a {blue} {shape}. Which do I need? The one with the {red} {shape}.",
                      f"The first picture is a {red} {shape}. The next is a {blue} {other}. Pick by {rule} alone. Which picture matches the word {value}? The first one.") if num(0,1) else (
                      f"The first card has a {blue} {other}. The next has a {red} {shape}. I want the card with the {value} picture. That is the second card.")
    if task == "twin_drawings":
        return f"Two drawings each show {count(lo)} {thing}. How many {thing} did the artist draw altogether? Two groups of {lo} make {add(lo,lo)}."
    if task == "lost_row":
        return f"My page has {total} {thing} in two rows. The top row shows {first}. I cover the bottom row with a {red} strip. How many are hidden? {sub(total,first)}."
    if task == "last_place":
        k = num(3,10)
        return f"The {red} card with the {shape} comes last in a row of {k} cards. Starting at the first card, what place does it take? It is {ORDINAL[k]}."

    small,big = sorted(sample(range(5,96),2))
    gap = sub(big,small)
    if task == "gap":
        lines = order(f"{a} counts {big} {thing}.",f"{b} counts {small} {thing}.")
        return choose(f"{lines} How many more does {a} have? The difference is {big} minus {small}, or {gap}.",
                      f"{lines} To match {a}, {b} needs {gap} more. Check by adding {gap} to {small} to get {big}.",
                      f"Compare {big} {red} {thing} with {small} {blue} ones. Pair up one of each color. How many {red} ones are left over? {gap}.")
    if task == "unknown":
        return choose(f"The {p} is supposed to hold {big} {thing}. It already has {small}. How many more will fill it? {big} minus {small} gives {gap}.",
                      f"After {a} adds {small} {thing}, the count rises to {big}. What was the starting count? {gap}, because {gap} plus {small} is {big}.",
                      f"{a} gave away {small} {thing} and still has {gap}. Before that, {a} must have had {small} plus {gap}, or {big}.")
    if task == "transfer":
        moved = num(2,small-2)
        left,right = sub(small,moved),add(big,moved)
        verify(left+right==small+big)
        return choose(f"{a} starts with {small} {thing} and {b} with {big}. {a} hands {moved} to {b}. How many does each have now? {a} has {left} and {b} has {right}.",
                      f"The {red} {p} has {big} {thing} and the {blue} one has {small}. I move {moved} from the {blue} one to the {red} one. The new counts are {right} in the {red} one and {left} in the {blue} one.")
    if task == "digit":
        n=num(101,999)
        hundreds,rest = share(n,100)
        tens,ones = share(rest,10)
        which = num(0,2)
        unit = ("ones","tens","hundreds")[which]
        digit = (ones,tens,hundreds)[which]
        verify(n==hundreds*100+tens*10+ones)
        return choose(f"{a} counts {n} {thing}. Which digit is in the {unit} place? It is {digit}. Here that digit stands for {digit*10**which}.",
                      f"The number on the {red} ticket is {n}. Read it from the right. The ones digit is {ones}, the tens digit is {tens}, and the hundreds digit is {hundreds}.")
    if task == "bundle":
        tens,ones = num(2,9),num(2,9)
        n=add(mul(tens,10),ones)
        return choose(f"We bundle the {thing} in tens. I have {tens} full bundles and {ones} loose {thing}. The bundles hold {10*tens}. That makes {n} altogether.",
                      f"The {p} holds {n} {thing}. {a} packs them in groups of ten. There are {tens} full groups with {ones} left over.")
    if task == "even_pair":
        k=num(6,91)
        pairs,extra=share(k,2)
        parity="odd" if extra else "even"
        rem="one left over" if extra else "none left over"
        return choose(f"{a} sorts {k} {thing} into pairs. That makes {pairs} complete pairs with {rem}. So {k} is {parity}.",
                      f"Can all {k} {thing} in the {red} {p} be paired up? {'No' if extra else 'Yes'}. We get {pairs} pairs and have {rem}.")
    if task == "sequence":
        step,start=num(2,10),num(2,69)
        values=[start+i*step for i in range(5)]
        if num(0,1):
            values.reverse()
        i=num(1,3)
        verify(values[i-1]+values[i+1]==2*values[i])
        line=", ".join("blank" if j==i else str(x) for j,x in enumerate(values))
        return f"Count {'up' if values[0]<values[-1] else 'down'} by {step} on the {red} number strip. Fill the gap in {line}. The number between {values[i-1]} and {values[i+1]} is {values[i]}."
    if task == "order":
        x,y,z=sample(range(10,101),3)
        opening=order(f"{a} has {x} {thing}.",f"{b} has {y}.",f"{c} has {z}.")
        hi_first=bool(num(0,1))
        items=sorted([(x,a),(y,b),(z,c)],reverse=hi_first)
        by="largest" if hi_first else "smallest"
        return f"Three friends collect {thing}. {opening} Starting with the {by} collection, the order is {items[0][1]}, {items[1][1]}, then {items[2][1]}."
    if task == "length":
        item,unit=pick(UNITS)
        return choose(f"One {item} is {big} {unit} long. Another is {small} {unit} long. How much longer is the first? Subtract {small} from {big}. The difference in {unit} is {gap}.",
                      f"Two parts of the {item} measure {small} {unit} and {big} {unit}. With no overlap, their lengths add to {add(small,big)} {unit}.")
    if task == "seats":
        rows,num_each=num(2,9),num(3,12)
        seats=mul(rows,num_each)
        occupied=num(2,seats-2)
        return f"The {pick(['hall','bus','theater','tent','room'])} has {rows} rows of {num_each} seats. There are {seats} seats in all. With {occupied} seats taken, how many are empty? {seats} minus {occupied} leaves {sub(seats,occupied)}."
    if task == "claim":
        total=add(small,big)
        claim=total+pick([-2,-1,0,0,1,2])
        verdict="Yes" if claim==total else "No"
        return f"{a} counts {big} {thing} in one {p} and {small} in another. {b} says the total is {claim}. Is that right? {verdict}. The two counts add to {total}."
    if task == "gap_fill":
        return f"Our target count is {big} {thing}. I have {small} so far. Finish the addition aloud. {small} plus what makes {big}? The missing number is {gap}."
    if task == "equal_rows":
        k=num(5,38)
        return f"We split {mul(2,k)} {thing} into two equal rows. How many go in the second row? Half of {2*k} is {k}."
    if task == "coin_stack":
        return f"I have a stack of {big} identical coins. I move the top {small} to a new stack. Which stack is taller now? {'The first stack' if gap>small else 'The new stack' if gap<small else 'Neither'}. The counts are {gap} and {small}."

    groups,size = num(2,12),num(2,15)
    n = mul(groups,size)
    if task == "array":
        return choose(f"{a} puts {thing} in {groups} rows with {size} in each row. How many are there? Each row adds {size}, so {groups} times {size} gives {n}.",
                      f"I drew {groups} columns of {thing}, each {size} high. Counting by columns, I get {n} {thing}.",
                      f"There are {size} {thing} in each of {groups} equal piles. To count them all, multiply {size} by {groups}. The answer is {n}.")
    if task == "sharing":
        q0,extra=share(n,groups)
        verify(q0==size and extra==0)
        return choose(f"I share {n} {thing} equally among {groups} friends. Each friend gets {size}. Check by multiplying {size} by {groups} to get {n}.",
                      f"{a} packs {n} {thing} into groups of {size}. How many full groups are there? Dividing {n} by {size} gives {groups}, with none left over.",
                      f"A club receives {n} {thing} for its {groups} teams. With equal shares, how many does each team get? {size} per team.")
    if task == "leftovers":
        rem=num(1,groups-1)
        original=add(n,rem)
        verify(share(original,groups) == (size,rem))
        return choose(f"{a} divides {original} {thing} among {groups} children. Each child gets as many as possible in equal whole shares. The {groups} shares of {size} use {n}. That leaves {rem} to put aside.",
                      f"I have {original} {thing}. A full set needs {groups}. I can make {size} full sets, using {n} {thing}. How many remain? {original} minus {n} leaves {rem}.")
    if task == "buy":
        goods = pick(MONEY)
        coins = add(n,num(2,61))
        return choose(f"{a} buys {groups} {goods} for {size} coins each. The total price is {n} coins. Starting with {coins} coins, how many does {a} have left? {coins} minus {n} gives {sub(coins,n)}.",
                      f"The total price of {size} identical {goods} is {n} coins. Each costs the same. What is the price of one? Divide {n} by {size} to get {groups} coins.")
    if task == "elapsed":
        start = num(7*60,16*60)
        duration = num(12,170)
        end = add(start,duration)
        hours,mins = share(end,60)
        verify(hours < 24 and mins < 60 and end-start==duration)
        event=pick(["lesson","concert","show","trip","game","meeting","practice"])
        return choose(f"A {event} begins at {time_of(start)} and lasts {duration} minutes. Adding {duration} minutes to the start time gives a finish time of {time_of(end)}.",
                      f"The {event} starts at {time_of(start)} and ends at {time_of(end)} on the same day. How long does it last? The difference is {duration} minutes.")
    if task == "perimeter":
        w,h=sample(range(2,29),2)
        per=mul(add(w,h),2)
        verify(per==sum([w,h,w,h]))
        place=pick(["garden","field","yard","pen","court","play area","sand pit"])
        return choose(f"A rectangular {place} measures {w} meters by {h} meters. How far is one lap along its edge? Two sides of each length give {per} meters in all.",
                      f"The sides of the rectangular {place} are {w}, {h}, {w} and {h} meters long. Add the four lengths. The perimeter is {per} meters.")
    if task == "feet":
        animals=pick(["goats","horses","cows","pigs","sheep","dogs"])
        birds=pick(["hens","ducks","geese","pigeons","turkeys"])
        feet1,feet2=mul(groups,4),mul(size,2)
        return f"A picture shows {groups} {animals} and {size} {birds}. Count four legs for each of the {animals} and two for each of the {birds}. How many legs in all? The counts are {feet1} and {feet2}. Their sum is {add(feet1,feet2)}."
    if task == "halfway":
        item,unit=pick(UNITS)
        half=num(6,150)
        gone=num(2,half-2)
        return choose(f"The {item} measures {2*half} {unit}. A mark halfway along it splits it into two equal lengths. Each half measures {half} {unit}.",
                      f"The {item} is {mul(2,half)} {unit} long. The midpoint is {half} {unit} from the start. A mark lies {gone} {unit} from the start. The gap from the mark to the midpoint is {sub(half,gone)} {unit}.")
    if task == "race":
        speeds=sample(range(12,85),3)
        times=list(zip(speeds,(a,b,c)))
        winners=sorted(times)
        results=order(*(f"{name} took {t} seconds." for t,name in times))
        winner=pick([0,1,2])
        return f"Three runners started together on the same course. {results} Who finished {ORDINAL[winner+1]}? Shorter times come first. The order is {', '.join(who for _,who in winners)}. So the answer is {winners[winner][1]}."
    if task == "pattern":
        start=num(3,30)
        inc=num(2,10)
        jumps=num(3,9)
        end=add(start,mul(inc,jumps))
        verify(end==sum([inc]*jumps,start))
        return choose(f"A {red} marker starts at {start} on the number line. It jumps forward {inc} spaces at a time. Where is it after {jumps} jumps? It moves {inc*jumps} spaces and lands on {end}.",
                      f"{a} already has {start} {thing}. For {jumps} days, {b} gives {a} another {inc} each day. The new {thing} add up to {inc*jumps}, making {end} in all.")
    if task == "process":
        used = num(2,n-2)
        rest = sub(n,used)
        return choose(f"{a} opens {groups} packs of {size} {thing}. There are {n} altogether. After {used} go into the {p}, how many are left outside it? {rest}.",
                      f"{a} needs {n} {thing} to make {groups} sets of {size}. The {p} has just {used}. How many more are needed? Subtract {used} from {n} to get {rest}.")
    if task == "round_trip":
        first,second=sample(range(2,65),2)
        total=add(first,second)
        return f"The trail to the lake is {first} meters to a bridge and then {second} meters to the water. We return the same way. What distance do we walk? Each way is {total} meters. Both ways together make {mul(2,total)} meters."
    if task == "unused":
        bundles=num(2,18)
        used=num(1,bundles-1)
        rem=sub(bundles,used)
        check_left=sub(mul(bundles,size),mul(used,size))
        verify(check_left==mul(rem,size))
        return f"We open {used} of our {bundles} packs of {thing}. Each pack holds {size}. How many {thing} are still sealed up? The number of unopened packs is {rem}. That leaves {check_left} {thing} sealed up."
    if task == "seats_needed":
        riders=add(n,num(1,groups-1))
        verify(n<riders<=mul(groups,size+1))
        return f"An outing has {riders} children. Each van can take {groups} children. What is the smallest number of vans needed? The first {size} vans can take {n} children. One more is needed, making {size+1}."

    den = num(3,12)
    top = num(1,den-1)
    pack = num(2,25)
    total = mul(den,pack)
    used = mul(top,pack)
    verify(Fraction(used,total)==Fraction(top,den))
    if task == "portion":
        return choose(f"A collection has {total} {thing}. Exactly {top}/{den} are {red}. To find the count, divide {total} by {den} to get {pack}, then multiply by {top}. There are {used} {red} {thing}.",
                      f"{a} keeps {top}/{den} of {total} {thing} and shares the rest. Each of {den} equal parts contains {pack}. After keeping {used}, {a} can share {sub(total,used)}.")
    if task == "fraction":
        left = sub(total,used)
        frac=Fraction(left,total)
        verify(frac+Fraction(top,den)==1)
        return choose(f"A strip has {total} equal sections. I paint {used} of them {red}. What fraction is unpainted? The remaining {left} out of {total} give {frac} in lowest terms.",
                      f"{a} puts {used} of the {total} {thing} into a {red} {p}. The others go into a {blue} {p}. What fraction went into the {blue} one? There are {left} out of {total}, or {frac}.")
    if task == "simplify":
        common=gcd(used,total)
        fraction=Fraction(used,total)
        verify(common>1 and share(used,common)==(fraction.numerator,0) and
               share(total,common)==(fraction.denominator,0))
        return choose(f"Of {total} {thing}, {used} are {red}. The fraction is {used}/{total}. Divide both numbers by their greatest common factor, {common}. The result is {fraction}.",
                      f"There are {used} {red} squares in a pattern of {total} squares. To simplify {used}/{total}, divide the top and bottom by {common}. This gives {fraction}.")
    if task == "area":
        w,h=sample(range(4,41),2)
        x,y=num(2,w-1),num(2,h-1)
        size,cut=mul(w,h),mul(x,y)
        remain=sub(size,cut)
        verify(remain==w*(h-y)+(w-x)*y)
        return f"A sheet of {red} paper is {w} centimeters wide and {h} centimeters long. I cut a rectangle {x} by {y} centimeters from one corner. The full area was {size} square centimeters. Removing {cut} leaves {remain} square centimeters."
    if task == "volume":
        width,height,depth=sample(range(2,17),3)
        base=mul(width,depth)
        volume=mul(base,height)
        verify(volume==sum(base for _ in range(height)))
        return choose(f"The bottom layer of the {red} box fits {width} rows of {depth} unit cubes. Exactly {height} such layers fill it. How many cubes fit? There are {base} per layer, so the box holds {volume}.",
                      f"A solid rectangular stack is {width} cubes wide, {depth} deep and {height} high. One layer contains {base} cubes. Multiplying by {height} gives {volume} cubes in all.")
    if task == "discount":
        percent=pick([5,10,15,20,25,30,40,50,60,75])
        price=mul(20,num(2,90))
        saving,rem=share(mul(price,percent),100)
        verify(rem==0)
        paid=sub(price,saving)
        item=pick(["book","kite","coat","hat","bag","ball","clock","game","bicycle","ticket","toy","dress"])
        return choose(f"A {item} costs {price} coins before a {percent} percent discount. The saving is {percent} out of every hundred, or {saving} coins. The sale price is {paid} coins.",
                      f"The {item} is marked at {price} coins. The shop takes {percent} percent off. How much do I pay? The discount is {saving} coins, so I pay {price} minus {saving}, or {paid} coins.")
    if task == "travel":
        speed=num(25,92)
        hours=num(2,7)
        extra=num(2,75)
        total=add(mul(speed,hours),extra)
        return f"A train travels at {speed} kilometers per hour for {hours} hours. It then goes {extra} more kilometers before stopping. The first part covers {speed*hours} kilometers. Adding the last part gives {total} kilometers."
    if task == "average":
        ave=num(14,75)
        d,e=sample(range(2,ave-1),2)
        values=[ave-d,ave+e,ave+d-e]
        rng.shuffle(values)
        total=sum(values)
        verify(share(total,3)==(ave,0))
        return f"Three teams collect {values[0]}, {values[1]} and {values[2]} {thing}. What is the average per team? Add the counts for a total of {total}. Divide by three to get {ave}."
    if task == "overlap":
        one,two=sample(range(6,49),2)
        both=num(2,min(one,two)-1)
        unique=sub(add(one,two),both)
        verify(unique==one-both+two-both+both)
        game,sport=sample(["chess","soccer","tennis","basketball","badminton","volleyball","hockey"],2)
        return f"At camp, {one} children play {game} and {two} play {sport}. Of these, {both} play both games. How many play at least one of the two? Adding gives {one+two}, but it counts {both} children twice. Subtract {both} once to get {unique}."
    if task == "capacity":
        liters=num(2,17)
        ml=mul(liters,1000)
        pour=pick([120,150,180,200,240,250,300,350,400,450,500])
        count,rest=share(ml,pour)
        return f"The kitchen has {liters} liters of water, or {ml} milliliters. Each bottle takes {pour} milliliters to fill. We can fill {count} bottles with {count*pour} milliliters. That leaves {rest} milliliters."
    if task == "reverse":
        added=num(3,75)
        times=num(2,11)
        x=num(3,65)
        y=add(x,added)
        end=mul(y,times)
        verify(sub(share(end,times)[0],added)==x)
        return f"I think of a number, add {added} and multiply the result by {times}. The answer is {end}. What number did I start with? Work back. Divide {end} by {times} to get {y}. Subtract {added} to get {x}."
    if task == "calendar":
        day=num(0,6)
        ahead=num(9,190)
        weeks,rest=share(ahead,7)
        answer=DAYS[(day+rest)%7]
        verify(answer==DAYS[(day+ahead)%7])
        return f"Today is {DAYS[day]}. What day will it be in {ahead} days? That gives {weeks} full {'week' if weeks==1 else 'weeks'} and {rest} extra {'day' if rest==1 else 'days'}. Counting forward from {DAYS[day]} gives {answer}."
    if task == "edging":
        w,h=sample(range(5,50),2)
        gap=num(2,w-1)
        per=mul(add(w,h),2)
        return f"A rectangular garden measures {w} meters by {h} meters. A gate takes up {gap} meters of the boundary. I fence the rest. The whole boundary measures {per} meters, so I need {sub(per,gap)} meters of fencing."
    if task == "recover":
        return f"I saved {used} {thing}. That is exactly {top}/{den} of my original collection. How many did I have? One of the {den} equal parts holds {pack} because {used} divided by {top} is {pack}. All the parts together hold {total}."
    if task == "repackage":
        new_size=num(2,14)
        if new_size==size:
            new_size=16
        boxes,left=share(n,new_size)
        amount="one full box" if boxes==1 else f"{boxes} full boxes"
        return f"I unpack {groups} bags of {size} {thing} each. With all {n} {thing} together, I fill boxes of {new_size}. I get {amount} and have {left} left over."
    raise ValueError(task)
