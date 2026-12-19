# Step 3 Report: Optimized KMeans Clustering & Balance Guardrail

## Configuration
- **Input CSV:** `cleaned_articles.csv` (47,217 rows)
- **Input Embeddings:** `embeddings.npy` (`shape=(47217, 384)`)
- **Algorithm:** `KMeans` (`init="k-means++"`, `n_init=25`, `max_iter=400`, `random_state=42`)
- **Elbow `k`:** `7` | **Selected Optimal `k`:** `9`
- **Minimum Cluster Threshold:** `2,360` rows (`5%` of dataset)

## Model Selection Scan (`k = 4..10`)
| `k` | Inertia (WCSS) | % Inertia Drop | Cosine Silhouette (10,000 sample) |
| :---: | :---: | :---: | :---: |
| 4 | 22,645.84 | — | 0.0645 |
| 5 | 22,316.22 | 1.46% | 0.0588 |
| 6 | 22,026.65 | 1.30% | 0.0554 |
| 7 (`Elbow`) | 21,762.96 | 1.20% | 0.0572 |
| 8 | 21,571.72 | 0.88% | 0.0578 |
| 9 (`Selected`) | 21,404.96 | 0.77% | 0.0632 |
| 10 | 21,257.38 | 0.69% | 0.0647 |

## Before Merging (Raw Clusters at `k=9`)
| Raw Cluster | Articles | Share |
| :--- | :---: | :---: |
| Raw Cluster 0 | 2,638 | 5.6% |
| Raw Cluster 1 | 4,137 | 8.8% |
| Raw Cluster 2 | 5,842 | 12.4% |
| Raw Cluster 3 | 6,756 | 14.3% |
| Raw Cluster 4 | 4,968 | 10.5% |
| Raw Cluster 5 | 5,435 | 11.5% |
| Raw Cluster 6 | 6,127 | 13.0% |
| Raw Cluster 7 | 6,093 | 12.9% |
| Raw Cluster 8 | 5,221 | 11.1% |

## Imbalance Guardrail (Centroid Cosine Merges)
- All clusters exceeded the minimum share threshold; 0 merges needed.

## After Merging (Final Balanced Clusters)
| Cluster ID | Articles | Share |
| :--- | :---: | :---: |
| Cluster 0 | 2,638 | 5.6% |
| Cluster 1 | 4,137 | 8.8% |
| Cluster 2 | 5,842 | 12.4% |
| Cluster 3 | 6,756 | 14.3% |
| Cluster 4 | 4,968 | 10.5% |
| Cluster 5 | 5,435 | 11.5% |
| Cluster 6 | 6,127 | 13.0% |
| Cluster 7 | 6,093 | 12.9% |
| Cluster 8 | 5,221 | 11.1% |

## Cluster Inspection (For Final Category Labeling)
### Cluster 0 (2,638 rows | 5.6%)
- **Top TF-IDF Terms:** space, earth, scientists, moon, nasa, title, summary, new
- **Sample Headlines:**
  - Two monster black holes from the dawn of time defy explanation
  - Artemis III astronauts meet their spacecraft
  - International Space Station - Everything you need to know about the orbital laboratory
  - Toyota's Scion is back, starting with an American-made, 25-mph kei truck
  - Rural Delivery: Lake and logs different cases
### Cluster 1 (4,137 rows | 8.8%)
- **Top TF-IDF Terms:** team, league, title, match, summary, players, nfl, game
- **Sample Headlines:**
  - Aaron Rodgers' replacement reveals Steelers stars 'rallied around' head coach Mike McCarthy after veteran QB's explosive interview
  - Ultimate team man Adam Selwood remembered
  - Why Man Utd face a race against time to confirm Pochettino appointment
  - Golf: NZ team calls on Smith after 13 years
  - Temple Stomps Tulane 55-37
### Cluster 2 (5,842 rows | 12.4%)
- **Top TF-IDF Terms:** trump, president, title, summary, election, political, democrats, article
- **Sample Headlines:**
  - Trump says Iran regime change 'probably doable', but what is his endgame?
  - Dardo Lopez-Dolz
  - The Brazilian playbook for defending democracy
  - Victorian election 2026 as it happened: Ben Carroll concedes as Labor's vote collapses; Jess Wilson to become Victoria's first elected female premier
  - Mexico's President Shook A 92-Year-Old Woman's Hand. Not Just Any Woman - She's The Mother Of El Chapo.
### Cluster 3 (6,756 rows | 14.3%)
- **Top TF-IDF Terms:** title, summary, bbc, new, film, like, life, highlights
- **Sample Headlines:**
  - Nobody's a Stranger When You Play "No Letting Go"
  - NYC's Best Mexican Sandwiches
  - A BioWare documentary is set to arrive next year
  - Carly Rae Jepsen reacts as GTA 6 sends 'Run Away With Me' streams soaring by 1,100%
  - The loneliest peptide party in New York
### Cluster 4 (4,968 rows | 10.5%)
- **Top TF-IDF Terms:** company, market, billion, title, summary, million, stock, prices
- **Sample Headlines:**
  - Mortgage rates Wednesday, Nov. 4, 2026
  - Nvidia stock plunges 14%, wraps up longest weekly losing streak since 2008 financial crisis
  - Hong Kong arts, sports funding must bring positive returns, tourism chief says
  - Outlook Went Down? Microsoft May Owe You Money
  - How Airbnb cofounder and U.S. Design Chief Joe Gebbia fixed a $100 million government problem for $1.5 million
### Cluster 5 (5,435 rows | 11.5%)
- **Top TF-IDF Terms:** symptoms, health, like, treatment, title, summary, help, benefits
- **Sample Headlines:**
  - Professional golfer MJ Daffue diagnosed with brain tumor weeks after earning his tour card as he shares heartbreaking statement
  - 11 options for nonhormonal birth control
  - Antiphospholipid syndrome: Symptoms, treatment, and diagnosis
  - Reactive arthritis: Symptoms, risk factors, and treatment
  - 15 Types of Avocado
### Cluster 6 (6,127 rows | 13.0%)
- **Top TF-IDF Terms:** title, summary, police, uae, incident, dubai, man, reported
- **Sample Headlines:**
  - Bahrain says Iran hits industrial site causing fire as tankers struck in Hormuz
  - Salim Mehajer charged with domestic violence offences
  - NATO agrees to hand Afghans security lead
  - Pair of popular Sydney beaches shut after whale carcass washes ashore
  - Makkah alliance turns commitment into action
### Cluster 7 (6,093 rows | 12.9%)
- **Top TF-IDF Terms:** ai, title, summary, data, nvidia, like, company, tech
- **Sample Headlines:**
  - Google turns Gemini towards medical paperwork
  - This AI Tamagotchi Turns Everyday Objects Into Needy Virtual Pets
  - The $1M AI Trust Bet: Can we truly trust an AI agent to run influencer marketing?
  - This Tiny Titanium Smart Ring Is Actually a Powerful AI Meeting Recorder
  - How to set up EV routing on CarPlay and Android Auto
### Cluster 8 (5,221 rows | 11.1%)
- **Top TF-IDF Terms:** offers, deals, features, amazon, best, apple, sale, price
- **Sample Headlines:**
  - Starbucks is launching an incredibly sweet Winnie the Pooh collection - how to buy
  - Anker's P1i Portable Projector Has Rotatable Speakers You Can Point at Your Ears
  - Refresh your patio: Bed Bath & Beyond is having major sale on outdoor rugs with items up to 70%
  - The best Cyber Monday SSD, microSD, and flash drive deals let you reup on memory
  - Here's where you can preorder the new OLED-equipped iPad Mini
