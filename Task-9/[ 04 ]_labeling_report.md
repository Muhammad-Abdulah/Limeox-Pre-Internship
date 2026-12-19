# Step 4 Report: Category Mapping & Label Quality Audit

## Overview
- **Input CSV:** `clustered_articles.csv` (47,217 rows)
- **Output CSV:** `labeled_articles.csv` (includes `category`, `label_id`, `centroid_sim`, `confidence_margin`)
- **Total Classes:** `9`
- **Overall High-Margin Share (`margin >= 0.02`):** `74.4%`

## Class Distribution & Centroid Confidence
| Label ID | Category | Articles | Share (%) | Mean Centroid Sim | High-Margin Share (`>=0.02`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 6 | `Science & Space` | 2,638 | 5.59% | 0.7211 | 74.3% |
| 7 | `Sports` | 4,137 | 8.76% | 0.7798 | 89.6% |
| 5 | `Politics & Elections` | 5,842 | 12.37% | 0.7713 | 73.8% |
| 3 | `Entertainment & Culture` | 6,756 | 14.31% | 0.7175 | 66.5% |
| 1 | `Business & Markets` | 4,968 | 10.52% | 0.7426 | 65.9% |
| 4 | `Health & Wellness` | 5,435 | 11.51% | 0.7185 | 86.3% |
| 8 | `World & Crime News` | 6,127 | 12.98% | 0.7289 | 63.6% |
| 0 | `AI & Technology` | 6,093 | 12.90% | 0.7515 | 73.4% |
| 2 | `Deals & Shopping` | 5,221 | 11.06% | 0.7230 | 83.1% |

## Random Sample Audit (15 Headlines per Category)
### `Science & Space` (Cluster 0 -> Label 6 | 2,638 rows | High-Margin: 74.3%)
  - GTA 6 animals guide: What you can spot, pet, hunt, and fish for in Leonida
  - Centuries of wonder: Explore Spain's 15 UNESCO World Heritage Cities
  - Environmental engineering
  - 5 horror franchises that went to space... and one that absolutely should have but didn't
  - What to pack for Aug. 12's epic sky show
  - A fiery end to a NASA mission that captured some of the universe's brightest events
  - The view from the edge of a sparkling spiral galaxy
  - How common are Super Cells? Karl Llinders explains Dubbo's freak storm
  - Double asteroid solar eclipse caught on camera
  - Icy moons may hold on to their underground oceans even after being smashed apart
  - On this day in space! Nov.22, 1989: NASA launches space shuttle Discovery on classified STS-33 mission for the US military
  - James Webb telescope discovers ultra-rare ring galaxy just 2 billion years after the Big Bang
  - Gulf Stream
  - Earth's hidden daytime auroras revealed from space
  - Dead Sea scrolls
### `Sports` (Cluster 1 -> Label 7 | 4,137 rows | High-Margin: 89.6%)
  - BBC Audio | Leicester City: When You're Smiling | Baby You're Bristrić Man
  - BBC Audio | Leicester Tigers Rugby Show | Too soon for alarm bells?
  - Birmingham City news, fixtures, results and transfer updates
  - Who had a game to forget? - player ratings for Everton v Liverpool
  - Corned Beef Is King At Attman's Deli Super Bowl Sunday
  - Ugle-Hagan fronts Gold Coast cameras
  - UAE's top padel player Fares Al Janahi makes health his No. 1 priority
  - Aruba Thông tin chung
  - Stockport County Thông tin chung
  - Puerto Rico Thông tin chung
  - The N.H.L.'s Most Philosophical Goalie
  - Rugby League: Tough times for coaches
  - Blackhawks Acquire Defenseman Gustav Forsling From Canucks
  - Orioles FanFest Another Home Run This Year
  - Saeed delights UAE with gold in Dakar Youth Olympic Games
### `Politics & Elections` (Cluster 2 -> Label 5 | 5,842 rows | High-Margin: 73.8%)
  - Bernie Sanders Saw This Coming
  - Federal judge rips 'lazy' lawyers for filing motions with 'blatant AI slop'
  - France and Germany want deal by year-end to 'Le Pen-proof' next EU budget and Ukraine funding
  - Inquiry finds faults with Maori agency contracts
  - Elon Musk admits he 'got carried away' leading DOGE
  - Jonathan Adelman
  - John F. Downing
  - UK to stick with 'deeply flawed' Cop summits, says senior minister
  - Ben-Dror Yemini
  - Democrats try to figure out how not to get swept away by the blue wave
  - The progressive plan to reclaim the working class
  - White House Discussing Howard Lutnick's Future As Commerce Secretary, People Familiar Say
  - Will Trump "Annihilate" Or "Negotiate" With Iran?
  - Meet the people who want peptides to be made in America
  - Can Democrats Win Back Labor?
### `Entertainment & Culture` (Cluster 3 -> Label 3 | 6,756 rows | High-Margin: 66.5%)
  - Why Elon Musk is so obsessed with this violently xenophobic Armie Hammer movie
  - Today's NYT Mini Crossword Answers for Jan. 11
  - King Charles joins Princess Kate to promote 'Heal' in new message
  - Nigeria's forgotten king of boogie and his 30-year comeback
  - Today's Hurdle hints and answers for October 26, 2026
  - Helen Sharp died at 40 in the Learjet crash. Friends say she lived life to the fullest.
  - Dolly Parton's faith, love and charity; Holy Cross 25 years on
  - Brand accused of further violence as he begins 10-and-a-half-year jail sentence
  - Druski on 'Hot Ones', Ariana Grande on 'Las Culturistas': 5 of the internet's favorite podcasts this week (Nov. 27)
  - Joe Jonas welcomes Christmas season in Olivia Rodrigo fashion
  - 'Star Wars: The Mandalorian and Grogu' Drops Super Bowl Trailer
  - Dialogue: Just what have I achieved after two years of typing?
  - Frail DoorDash driver, 79, who can barely walk has life transformed after delivering chicken to kind-hearted Texas woman
  - Marvel's final 'Doomsday' trailer hints at why three superhero worlds must unite
  - A catch-up with award winning Bush Poets Mel and Susie
### `Business & Markets` (Cluster 4 -> Label 1 | 4,968 rows | High-Margin: 65.9%)
  - An affluent southern Vermont town considers adding housing - or keeping green space
  - Niger leader woos Saudi investors
  - Millennials and Gen Z are all grown up. They're spending big on the toys they loved as kids.
  - UAE hiring up 16% as jobs paying up to Dh10,000 lead the recovery
  - Current ARM mortgage rates report for Nov. 18, 2026
  - Inventec | Company Overview & News
  - I was at Facebook for its IPO, and I can tell Anthropic is not ready to go public
  - Capita boss steps down after Civil Service pension scheme failures
  - Eliminating styrofoam protective packaging
  - Etisalat | Company Overview & News
  - Canadian banks and insurers expand into the UAE market
  - Grace Williams
  - Getting to Yes and What Happens Next: An Unfiltered Chat with a Top VC
  - Being scammed is 'such a challenge to overcome'
  - Industrial Bank | Company Overview & News
### `Health & Wellness` (Cluster 5 -> Label 4 | 5,435 rows | High-Margin: 86.3%)
  - Managing Mantle Cell Lymphoma
  - Giving up smoking can improve psychological quality of life
  - Insecticide
  - Gut bacteria diversity improves with exercise, study shows
  - 'We feed and wash her': Severe ME leaves woman bedbound for five years
  - Tic disorders: Causes, types, and diagnosis
  - Smart glasses could replace your monitor but they shouldn't - here's why
  - Menstrual cramps: Symptoms, treatment, and causes
  - Added sugar: What you need to know
  - The Best Multiuse Air Purifiers Do More Than Just Clean the Room
  - Meta will now notify parents if their child searches for self-harm-related terms on Facebook.
  - Reduce energy bills by never leaving 4 energy-draining home appliances on standby
  - Antifreeze protein
  - Pinworms (threadworms): Symptoms, causes, and treatments
  - Environmental impact assessment
### `World & Crime News` (Cluster 6 -> Label 8 | 6,127 rows | High-Margin: 63.6%)
  - Photos: Egypt minister visits hospitals after 31 killed, 21 injured in Giza fire
  - FBI: 2 Men Face Federal Charges In Separate Serial Bank Robberies
  - Download now
  - Libya suspects drone strike caused Benghazi blast
  - UAE braces for five days of possible rain and fog
  - Ubisoft is shutting down a studio and laying off Assassin's Creed staff.
  - Europe hit by another wave of grocery store freezer hacks
  - India withdraws temporary domestic airfare caps from March 23
  - Intruder stabs South Korean school staff days after being sacked for stalking
  - The rediscovery of Islam by Muslims and its global impact
  - ICE is bringing back pandemic-style lockdowns
  - Sadiq Khan given extra £162m to combat rough sleeping in London
  - Met Police still institutionally racist, misogynistic and homophobic - new report
  - Gaza faces toxic contamination for generations, report warns
  - TVNZ charter to feature news, local programmes
### `AI & Technology` (Cluster 7 -> Label 0 | 6,093 rows | High-Margin: 73.4%)
  - Sean Jackson
  - The AI safety showdown: Max Tegmark on government, Anthropic, and what's next
  - Bruce Stewart
  - I built a robot to push back against delivery bots and bring art to the streets
  - Google is sending a data center into space
  - Why the founders who took on a $2.5 trillion trade gap are now betting on agentic payments
  - AI to change 40% of job skills by 2030: Are UAE students ready for the future of work?
  - NY Governor Kathy Hochul signs law banning harmful AI chatbot features for kids.
  - How to Watch AMD's Keynote Presentation Livestream at CES 2026
  - Why small businesses and startups are using affiliate marketing to find their next customer
  - Juniper Foo
  - Trump's strange flirtation with AI socialism, explained
  - The Busy Bar can now run custom apps.
  - Austria finds Microsoft 'illegally' tracked students: Privacy campaign group
  - Maybe Chatbots Shouldn't Get to Say 'I' or 'Me'
### `Deals & Shopping` (Cluster 8 -> Label 2 | 5,221 rows | High-Margin: 83.1%)
  - Ace Combat 7 Leads PS Plus February Lineup With Undisputed, Subnautica: Below Zero and Ultros
  - Top Loop Earplugs Promo Codes: 20% Off Quiet 2, Sweet Dreams, and Gift Sets
  - Samsung and Google are raising prices on their budget phones
  - The popular Apple features you won't be getting with the iPhone Duo
  - Best Apple Mac mini deal: New 2026 mini desktop hits $779.99 at Amazon
  - It's a great time to give your small kitchen appliances a refresh - these 21+ Cyber Monday deals are worth shopping
  - Amazon Deals of the Day: Restock Your AAA Batteries for 40% Off
  - Save up to 60% on popular women's sneakers from Nike, Hoka, On, Adidas, Kizik and More
  - Is Nintendo Switch Online still worth it in 2026?
  - Stephen Turner
  - This PDF converter and editor is $23.99 for life, no Acrobat subscription required
  - YouTube is reportedly gearing up to offer audiobooks
  - This Projector Is So Well-Engineered, It Even Makes Bad Movies Look Good
  - The Prime Day deals so good we shopped them at work
  - Spending time with the Echo Time - a smart clock that senses you sleeping
