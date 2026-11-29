# Träning och oberoende utvärdering av en modell för igenkänning av historisk svensk handskrift: En jämförelse mellan Loghi-HTR och Swedish Lion Libre

**Dennis**  
*Arbetsmanuskript för granskning av medförfattare*

[LaTeX-version för Overleaf](ArchiveTrust_HTR_manuscript.sv.tex)

## Sammanfattning
I denna studie undersöks hur en modell för handskriftsigenkänning, tränad från grunden på offentligt tillgängligt svenskt arkivmaterial, presterar i jämförelse med Swedish Lion Libre, en etablerad TrOCR-baserad modell. En Loghi-HTR-modell tränades på cirka 562 000 bilder av historiska svenska textrader från elva arkivsamlingar. På en fast intern valideringsmängd uppnåddes en teckenfelfrekvens (CER) på 9,98%. Ett externt benchmarkmaterial konstruerades därefter utifrån studenttranskriberade domböcker från Svea hovrätt från 1700-talet. Vid en granskning av referenstranskriptionernas fullständighet identifierades sannolikt okorrigerade automatiska transkriptioner, vilket ledde till att 35 sidor uteslöts före utvärderingen av modellerna. Det slutliga materialet omfattade 4 627 rader fördelade på 105 sidor. På identiska radbilder uppnådde Loghi 32,70% CER och 67,53% ordfelfrekvens (WER), jämfört med 18,42% respektive 43,63% för Lion. En parad klusterbootstrap med sida som urvalsenhet gav ett 95-procentigt intervall på 13,30–15,25 procentenheter för Lions lägre CER. Ytterligare experiment visade att bredden i beam search endast förklarade en liten del av skillnaden och att utfyllnad av smala radbilder inte förbättrade igenkänningen. Även batchberoende prediktioner identifierades vid inferens med Loghi, men den observerade effekten förklarade inte den övergripande prestandaskillnaden. Resultaten visar betydelsen av extern utvärdering, referensmaterialets kvalitet och reproducerbar inferens vid bedömning av modeller för historisk handskriftsigenkänning.

**Nyckelord:** historisk handskriftsigenkänning; Loghi; Swedish Lion Libre; TrOCR; extern utvärdering; benchmarkkonstruktion; arkivhandlingar.

## 1. Inledning
Historiska handskrivna handlingar blir i allt större utsträckning tillgängliga som digitala bilder. För att göra dem sökbara behöver emellertid textinnehållet transkriberas. Automatisk handskriftsigenkänning (Handwritten Text Recognition, HTR) gör det möjligt att framställa sådana transkriptioner i stor skala, men resultatet beror på materialet, träningsdata och de transkriptionsprinciper som använts för att ta fram referenstexten. En låg felfrekvens på en datamängd behöver inte innebära en låg felfrekvens på en annan. Det är särskilt relevant för historiska handlingar, där handstilar, ortografi och dokumentens skick varierar betydligt.

Utgångspunkten för projektet var en fråga om tillförlitligheten hos automatiserad dokumentigenkänning. Inledningsvis utvecklades ett leverantörsoberoende OCR-ramverk för att bevara råa prediktioner, proveniens och skillnader mellan resultaten, snarare än enbart den resulterande transkriptionen. Projektet avgränsades därefter till historisk svensk handskrift och slutligen till träning och utvärdering av en särskild HTR-modell.

Tillgången till Loghi-verktygen [2](#ref-2) och det träningsmaterial som Riksarkivet gjort offentligt tillgängligt [6](#ref-6) möjliggjorde en mer konkret frågeställning: hur långt går det att komma med en modell som tränas från grunden på offentlig historisk svensk handskrift, och hur presterar den i jämförelse med Swedish Lion Libre på samma externt tillhandahållna material?

Syftet var inte att etablera ett nytt bästa resultat inom forskningsområdet, utan att mäta skillnaden under dokumenterade förhållanden och undersöka om någon del av den kunde förklaras av hur modellen tränades eller användes. Studien omfattar därför även de experiment som inte gav önskat resultat, i stället för att enbart redovisa den bästa kontrollpunkten och dess slutresultat.

Arbetet utgår från tre frågor: (i) hur valideringsresultaten förändras mellan olika träningsförfaranden för Loghi, (ii) hur den slutliga modellen presterar i jämförelse med Lion på ett låst externt benchmarkmaterial på radnivå, och (iii) om specifika mekanismer i avkodningen eller bildförbehandlingen kan förklara den observerade externa prestandaskillnaden.

## 2. Relaterad forskning
HTR har utvärderats på en rad historiska dokumentsamlingar, där särskilda benchmarkmaterial ger en gemensam grund för jämförelse av igenkänningsmetoder [1](#ref-1). Sådana jämförelser kräver att både indata och referenstext definieras. I system som arbetar på sidnivå kan fel i layoutanalys, raddetektering och läsordning påverka den slutliga transkriptionen. En jämförelse på radnivå isolerar igenkänningssteget mer direkt, även om skillnader i bildförbehandling fortfarande är relevanta.

Loghi är ett öppet ramverk för layoutanalys och textigenkänning i historiska dokument [2](#ref-2). Den Loghi-modell som används här kombinerar konvolutionella och rekurrenta komponenter med Connectionist Temporal Classification (CTC), vilket möjliggör sekvensigenkänning utan att enskilda tecken behöver positionsbestämmas under träningen [3](#ref-3). TrOCR kombinerar i stället en bildkodare och en textavkodare baserade på Transformer-arkitekturen och använder förtränade representationer [4](#ref-4). Swedish Lion Libre är en TrOCR-baserad modell anpassad till historisk svensk handskrift av Riksarkivet och dess samarbetspartner [5](#ref-5).

Publiceringen av Lions träningsmaterial är av särskilt intresse för denna studie. Den gör det möjligt att träna en alternativ modell med material från samma offentliga samling. Det innebär dock inte att modellerna har identisk träningshistorik eller att eventuella skillnader i noggrannhet enbart kan tillskrivas arkitekturen. Jämförelsen i denna artikel gäller därför två igenkänningssystem under fasta konfigurationer, inte en kontrollerad ablationsstudie av CTC- respektive Transformer-arkitekturer.

## 3. Träningsexperiment
### 3.1 Träningsmaterial och utvärdering
Det slutliga träningsmaterialet omfattade cirka 562 123 radbilder från elva arkivsamlingar i Riksarkivets offentliga träningsmaterial för Swedish Lion Libre [6](#ref-6). Experimenthistoriken finns dokumenterad i ArchiveTrusts kodförråd [7](#ref-7). En fast mängd om 1 000 valideringsrader från samma datadistribution utvärderades med Levenshteinbaserad CER och WER. Samma mängd användes genomgående i de redovisade träningsjämförelserna. I varje körning valdes den kontrollpunkt som identifierats som bäst vid valideringen, `best_val`.

Valideringsmängden betraktas inte som en oberoende testmängd. En ytterligare avskild testmängd på 810 rader utvärderades aldrig, och de ursprungliga manifesten för datauppdelningen finns inte längre kvar i kodförrådet, även om deras hashvärden har dokumenterats. Den primära externa utvärderingen i avsnitt 4 genomfördes separat efter att träningen avslutats.

### 3.2 Träningsförfaranden
Tre träningsförfaranden undersöktes. I experiment 0 finjusterades en förtränad Loghi-modell genom att träningsmaterialet delades upp i 57 delmängder, vilka bearbetades i separata träningskörningar. Vid granskning av träningsprocessen framkom att optimeraren och schemat för inlärningshastigheten återskapades mellan körningarna. Det som inledningsvis betraktades som en kontinuerlig genomgång av träningsmaterialet var därmed inte likvärdigt med en konventionell kontinuerlig träningsepok.

I experiment 1 ersattes detta förfarande med kontinuerlig finjustering på hela träningsmaterialet. I experiment 2 användes den rekommenderade Loghi-arkitekturen, som tränades från grunden med en tokeniserare med 124 tecken. Båda förfarandena utvärderades på samma valideringsmängd. Det tidigare experimentet med delmängder bevarades som jämförelsepunkt med en känd metodologisk begränsning.

**Tabell 1.** Bästa rapporterade valideringsresultat för de tre träningsförfarandena. Resultaten avser olika träningshistorik och ska inte tolkas som en ablationsstudie med likvärdig beräkningsinsats.

| Träningsförfarande | CER (%) | WER (%) |
| –- | –-: | –-: |
| Exp. 0: finjustering i delmängder | 17,28 | 49,45 |
| Exp. 1: kontinuerlig finjustering (5 epoker) | 13,10 | 40,27 |
| Exp. 2: träning från grunden (7 epoker\*) | 9,98 | 32,73 |

\*Den sista epoken återupptogs efter ett avbrott från enbart modellvikterna, med ny optimerare och omstartat schema för inlärningshastigheten.

### 3.3 Träningsresultat och val av kontrollpunkt
Tabell 1 visar de bästa observerade valideringsresultaten. Modellen som tränades från grunden förbättrades från 19,18% CER vid epok 1 till 10,11% vid epok 6 och 9,98% vid epok 7 (figur 1). Den kontinuerligt finjusterade modellen nådde 13,10% vid epok 5. Detta är empiriska resultat från de använda träningsförfarandena, inte belägg för att träning från grunden generellt är bättre än finjustering.

Den kontinuerliga träningskörningen över sju epoker avbröts kort efter att den sista epoken påbörjats. I stället för att starta om hela körningen återupptogs träningen från de verifierade modellvikterna vid epok 6, med en ny optimerare och ett omstartat schema för inlärningshastigheten. Den resulterande kontrollpunkten utvärderades separat på den fasta valideringsmängden, men den sista epoken kan inte betraktas som en obruten fortsättning av den föregående optimeringsprocessen. Den begränsade förbättringen mellan epok 6 och 7 kan därför inte användas för att fastställa konvergens.

Den slutliga kontrollpunkten, `loghi-swedish-scratch-exp2-epoch7`, låstes och bevarades för den externa jämförelsen. Varken kontrollpunkten eller dess konfiguration anpassades därefter till det externa materialet.

**Figur 1.** Rapporterad CER vid validering för de två kontinuerliga träningsserierna. Markeringen vid epok 7 avser den sjunde epoken, där träningen återupptogs med omstartad optimerare.

Träningskurvans värden (CER, %):

| Epok | Kontinuerlig finjustering | Träning från grunden |
| –-: | –-: | –-: |
| 1 | 17,47 | 19,18 |
| 2 | 15,22 | 14,87 |
| 3 | 14,19 | 12,57 |
| 4 | 13,39 | 11,45 |
| 5 | 13,10 | 10,75 |
| 6 | – | 10,11 |
| 7 | – | 9,98 \* |

\* Fortsättning från enbart modellvikter.

## 4. Konstruktion av det externa benchmarkmaterialet
### 4.1 Källmaterial
En extern samling historiska svenska domstolshandlingar tillhandahölls av Anders Hast. Leveransen omfattade 14 exportjobb från Transkribus med 237 sidbilder och 10 557 textrader, samt annoteringar i PAGE XML och ALTO. De inkluderade handlingarna från Svea hovrätt hade transkriberats av studenter. Fullständiga transkriptionsriktlinjer och fullständig proveniens för modellernas tidigare träning fanns inte tillgängliga.

Före utvärderingen av modellerna dokumenterades förfarandet i ett benchmarkprotokoll, inklusive primära avkodningsinställningar, hantering av misslyckade prediktioner, normaliseringsregler, beskärningsprinciper och regler för ändring eller exkludering av referenstext [7](#ref-7). PAGE XML valdes som auktoritativt annoteringsformat. Samlingar med saknad eller otillräcklig referenstext, orelaterade exempeldokument samt samlingar märkta som tränings- eller valideringsmaterial med osäker proveniens uteslöts. Rader med olösta redaktionella markeringar hölls utanför primärmängden. Inledande och avslutande blanktecken togs bort enligt dokumenterade beslut. Interna blanktecken, historisk stavning, interpunktion och diakritiska tecken bevarades i övrigt, med Unicode NFC-normalisering. Den ursprungliga transkriptionen bevarades separat.

### 4.2 Granskning av referenstranskriptionernas fullständighet
Den första låsta versionen omfattade 6 486 rader fördelade på 140 sidor. Vid en efterföljande granskning av fullständigheten, men fortfarande innan någon av modellerna körts på materialet, identifierades sidor med mönster som överensstämde med okorrigerade automatiska transkriptioner från Transkribus. En stratifierad visuell stickprovsgranskning med fast slumpfrö gav stöd för denna tolkning. Det gick därför inte att med rimlig säkerhet betrakta dessa sidor som en oberoende korrigerad referens. Beslutet blev att utesluta de berörda sidorna i stället för att försöka korrigera enskilda ord efter att ha sett modellernas prediktioner.

Beslutet innebar att 35 sidor och 1 859 rader uteslöts. Den första versionen bevarades oförändrad som historiskt underlag men markerades som ersatt, och en andra version låstes. Tabell 2 visar det resulterande materialet. Den kvarvarande referenstexten ändrades inte genom denna ytterligare exkludering. Varje radbild beskars med den omslutande rektangeln för den annoterade radpolygonen, avgränsad till sidbildens kanter vid behov. Båda modellerna fick identiska beskurna radbilder.

**Tabell 2.** Steg i framtagandet av benchmarkmaterialet. Den första låsta versionen ersattes före inferens; endast den slutliga versionen poängsattes.

| Steg | Sidor | Rader |
| –- | –-: | –-: |
| Ursprunglig leverans | 237 | 10 557 |
| Första låsta versionen | 140 | 6 486 |
| Slutlig låst version | 105 | 4 627 |

Det slutliga benchmarkmaterialet omfattar fyra dokument, 166 201 referenstecken och 28 872 referensord. En partiell kontroll av överlappning mot den kända delmängden från Svea hovrätt i den offentliga träningssamlingen identifierade inga starka tecken på kontaminering bland de inkluderade raderna. Det innebär inte att det är fastställt att modellerna aldrig tidigare exponerats för relaterat material. Båda modellerna använder material från samma offentliga träningssamling, och den exakta träningsproveniensen kunde inte rekonstrueras i sin helhet.

Samtliga inkluderade sidor har fortfarande status `IN_PROGRESS` i Transkribus. Granskningen avlägsnade en specifik sannolik källa till referensfel men certifierade inte den återstående transkriptionen. Utvärderingen mäter därmed överensstämmelse med en granskad referens, inte överensstämmelse med en oberoende fastställd felfri transkription.

## 5. Jämförande utvärdering
### 5.1 Igenkänningskonfigurationer
De två modellerna utvärderades på samma låsta uppsättning radbilder. Loghi använde den avkodningskonfiguration som tidigare använts vid validering: beam-bredd 10, batchstorlek 16, slumpfrö 42 och icke-girig avkodning. Lion använde modellens egen genereringskonfiguration med fyra beams, förbud mot upprepning av n-gram med storlek 3, längdstraff 2,0, tidigt stopp, maximal längd 256 och utan sampling. Inställningarna fastställdes före de primära modellkörningarna. De representerar respektive modells etablerade konfiguration snarare än lika beam-bredder eller en sökning efter de mest gynnsamma inställningarna på benchmarkmaterialet.

Loghis kontrollpunktsfiler verifierades mot dokumenterade SHA-256-hashvärden, och inferensen genomfördes med en versionslåst containeravbildning. Lion laddades från Hugging Face-revisionen `aa79fcb1850bf3155ebc442570d6c6bfc0ac8100`. Båda modellerna kördes på en NVIDIA GeForce RTX 3070. Benchmarkmaterialet låstes den 27 september 2026 innan inferensen inleddes.

### 5.2 Felberäkning och statistisk analys
CER och WER beräknades med Levenshteins redigeringsavstånd. På teckennivå beräknades måttet för hela materialet som

$$
\mathrm{CER}=\frac{\sum_{i=1}^{n}(S_i+D_i+I_i)}{\sum_{i=1}^{n}N_i},
$$

där $S_i$, $D_i$ och $I_i$ betecknar teckenbyten, utelämningar och infogningar för rad $i$, och $N_i$ är antalet referenstecken på raden. WER beräknades på motsvarande sätt efter uppdelning av texten i ord avgränsade av blanktecken. Misslyckade eller saknade prediktioner behandlades som tomma strängar, och tomma prediktioner räknades separat. Ingen rad uteslöts på grund av att en modell gav ett otillfredsställande resultat. Prediktionerna normaliserades till NFC, och inledande och avslutande blanktecken togs bort enligt det fasta utvärderingsprotokollet.

En parad klusterbootstrap med sida som urvalsenhet användes för att kvantifiera osäkerheten i jämförelsen. De 105 sidorna drogs med återläggning i 2 000 replikat (slumpfrö 20260927), där parningen av modellprediktionerna inom varje dragen sida bevarades. Felfrekvenserna för hela materialet och skillnaderna mellan dem beräknades på nytt för varje replikat. De redovisade intervallen är 95-procentiga percentilintervall. Omsampling på sidnivå tar hänsyn till beroenden mellan rader på samma sida, men etablerar inte representativitet över oberoende arkivsamlingar.

### 5.3 Primärresultat

**Tabell 3.** Primärresultat på det låsta externa benchmarkmaterialet. Båda modellerna utvärderades mot samma 4 627 referensrader.

| Mått | Loghi | Lion |
| –- | –-: | –-: |
| CER (%) | 32,70 | 18,42 |
| WER (%) | 67,53 | 43,63 |
| Teckenbyten | 21 080 | 17 926 |
| Infogade tecken | 762 | 3 220 |
| Utelämnade tecken | 32 506 | 9 468 |
| Tomma prediktioner | 71 | 0 |
| Misslyckade rader | 0 | 0 |
| Andel helt korrekta rader (%) | 0,89 | 7,33 |

Primärresultaten redovisas i tabell 3. Lion hade 14,28 procentenheter lägre CER och 23,90 procentenheter lägre WER. De parade 95-procentiga bootstrapintervallen för Lions fördel var 13,30–15,25 procentenheter för CER och 22,60–25,28 procentenheter för WER. Lion hade lägre CER och WER på samtliga inkluderade dokument och sidor. Skillnaden gick i samma riktning i samtliga 2 000 bootstrapreplikat.

**Tabell 4.** CER och WER per inkluderat exportjobb från Transkribus. Resultaten per dokument är deskriptiva.

| Exportjobb | Rader | Loghi CER (%) | Lion CER (%) | Loghi WER (%) | Lion WER (%) |
| –- | –-: | –-: | –-: | –-: | –-: |
| 4502443 | 397 | 39,76 | 18,82 | 73,56 | 45,50 |
| 4502444 | 776 | 30,83 | 14,12 | 69,33 | 40,32 |
| 4502445 | 2 137 | 35,83 | 23,58 | 68,24 | 48,44 |
| 4502446 | 1 317 | 26,05 | 13,62 | 62,24 | 37,55 |

Den externt uppmätta teckenfelfrekvensen på 32,70% för modellen som tränats från grunden var avsevärt högre än den interna valideringens 9,98%. Det interna resultatet var användbart för att följa träningen, men gav inte en tillförlitlig uppskattning av felfrekvensen på detta externa material. Jämförelsen fastställer inte om skillnaden huvudsakligen uppstod till följd av variationer i handstil, annoteringspraxis, bildegenskaper, modellarkitektur eller träningsdistribution.

En separat definierad känslighetsanalys, där ett radavslutande bindestreck och motsvarande fortsättningstecken behandlades som likvärdiga, gav 32,56% CER för Loghi och 18,23% för Lion. Den primära jämförelsen påverkades inte i någon väsentlig omfattning av denna konvention.

## 6. Undersökning av prestandaskillnaden
Det primära benchmarkmaterialet lämnades oförändrat medan ytterligare experiment genomfördes för att förstå felprofilen. Dessa experiment var diagnostiska och deras resultat ska inte förväxlas med ett andra oberoende benchmark.

### 6.1 För korta prediktioner och radgeometri
Den mest påtagliga skillnaden var antalet utelämnade tecken: 32 506 för Loghi och 9 468 för Lion. Den genomsnittliga kvoten mellan prediktionens och referensens längd per rad var 0,80 för Loghi och 0,98 för Lion. För 26,2% av Loghis prediktioner var den genererade texten kortare än 75% av referenstextens längd. Motsvarande andel för Lion var 3,5%. Observationerna tyder på en systematisk tendens hos Loghi att producera för korta transkriptioner, snarare än en skillnad begränsad till teckenbyten.

De 71 tomma prediktionerna från Loghi uppvisade också avsevärt annorlunda bildgeometri än övriga rader. Medianbredden på de beskurna radbilderna var 86 pixlar, jämfört med 695 pixlar för övriga rader. Detta tydde på att korta eller smala bilder kunde vara särskilt svåra för modellen. En möjlig förklaring var att antalet tillgängliga CTC-tidssteg efter bildskalning inte var tillräckligt för vissa referenssekvenser. Observationen motiverade ett experiment, men var inte i sig tillräcklig för att fastställa mekanismen.

### 6.2 Beam search och utfyllnad till minimibredd
I det första diagnostiska experimentet varierades bredden i Loghis beam search. Girig avkodning gav 33,00% CER, jämfört med 32,70% vid beam-bredd 10. Antalet tomma prediktioner minskade visserligen från 91 till 71 vid den större bredden, men skillnaden på 0,30 procentenheter i CER är liten i förhållande till skillnaden på 14,28 procentenheter mellan Loghi och Lion.

I det andra diagnostiska experimentet fylldes smala radbilder ut till en fast minimibredd på 230 pixlar. Avsikten var att undersöka om ytterligare horisontell utfyllnad skulle minska förekomsten av för korta och tomma prediktioner. Regeln fastställdes före körningen av detta experiment. I stället för att förbättra igenkänningen ökade utfyllnaden antalet tomma prediktioner från 71 till 138, samtidigt som CER förändrades från 32,70% till 32,72%. Experimentet gav därmed inte stöd för den föreslagna åtgärden. Det utesluter inte alla tänkbara effekter av bildgeometrin, men motsäger den förutsägelse som gjordes för just detta utfyllnadsförfarande.

**Tabell 5.** Resultat från sekundära diagnostiska experiment med Loghi. Primärresultatet är oförändrat.

| Konfiguration | CER (%) | Tomma utdata |
| –- | –-: | –-: |
| Primär, beam 10 | 32,70 | 71 |
| Girig avkodning, beam 1 | 33,00 | 91 |
| Utfyllnad till minimibredd | 32,72 | 138 |

### 6.3 Batchberoende inferens
Utfyllnadsexperimentet synliggjorde ett separat reproducerbarhetsproblem. Vissa identiska radbilder gav olika transkriptioner när de placerades i olika inferensbatcher. Kontrollerade tester bekräftade att själva radbilden inte behövde förändras för att prediktionen skulle förändras. I den versionslåsta Loghi-implementationen fylldes bilder med varierande bredd ut till den maximala bredden inom batchen, och en gemensam maximal sekvenslängd överfördes till CTC-avkodaren.

En ändring implementerades för att överföra respektive bilds sekvenslängd. Isolerade enhetstester bekräftade att den ändrade avkodningsoperationen fungerade som avsett, men vid inferens på verkliga radbilder kvarstod batchberoendet. Det diagnostiska experimentet löste därmed inte mekanismen. En ytterligare möjlig förklaring är att utfyllnadens pixelvärden påverkar de konvolutionella särdragen före avkodningen, men detta undersöktes inte.

De observerade skillnaderna mellan prediktionerna var i regel små och förklarade varken problemet med tomma prediktioner eller någon väsentlig del av den övergripande CER-skillnaden. Det i förväg definierade stoppvillkoret krävde att batchberoendet skulle vara löst innan hela benchmarkmaterialet kunde utvärderas med ändringen. Villkoret uppfylldes inte, och något korrigerat CER-resultat för hela materialet redovisas därför inte.

## 7. Diskussion
Ett av de mer relevanta resultaten i denna studie är skillnaden mellan att en modell presterar väl på sitt eget valideringsmaterial och att den presterar väl på externt tillhandahållet material. Loghi-modellen som tränats från grunden nådde under 10% CER vid intern validering, men på det externa benchmarkmaterialet var felfrekvensen mer än tre gånger så hög. Att enbart redovisa det interna resultatet hade gett en missvisande bild av modellens noggrannhet på handlingarna från Svea hovrätt.

Träningsexperimenten visar också varför orkestreringen av träningsprocessen är en del av metodiken. Ett förfarande som bearbetar samtliga träningsexempel en gång behöver inte motsvara en kontinuerlig optimeringsepok om optimeraren återskapas upprepade gånger. Att återställa modellvikterna innebär inte heller att optimeringsprocessens tillstånd återställs. Dessa skillnader påverkar tolkningen av en inlärningskurva, även när den resulterande kontrollpunkten är fullt användbar för inferens.

Den externa jämförelsen aktualiserar ett annat metodologiskt problem: referenstranskriptionens tillförlitlighet. Upptäckten av sannolikt okorrigerade automatiska transkriptioner före poängsättningen innebar att benchmarkmaterialet behövde revideras. Om den ursprungliga referensen hade accepterats utan granskning hade utvärderingen delvis mätt överensstämmelse med automatiskt genererad text, utöver mänskligt transkriberat material. En granskning kan inte garantera att varje kvarvarande tecken är korrekt, men den gör urvalskriterierna explicita och ger andra forskare möjlighet att granska besluten.

De diagnostiska experimenten förklarade inte huvuddelen av skillnaden mellan modellerna. Loghis felprofil, med många utelämnade tecken, gick att mäta, medan den föreslagna utfyllnaden till minimibredd inte förbättrade resultatet och en bredare beam search endast gjorde liten skillnad. Upptäckten av batchberoende inferens motiverar vidare undersökning som ett reproducerbarhetsproblem i sig. Det vore emellertid för tidigt att tillskriva den externa prestandaskillnaden detta problem, valet av CTC eller avsaknaden av förträning. Dessa faktorer har inte isolerats experimentellt.

För arkivtillämpningar är CER i sig inte ett mått på användbarhet för varje ändamål. En transkription som ska användas för sökning kan tolerera fel som vore oacceptabla i en vetenskaplig utgåva. Denna studie mäter igenkänningsfel, inte hur effektiv den efterföljande informationssökningen är eller hur mycket arbete den manuella korrigeringen kräver. Sådana frågor behöver utvärderas separat.

## 8. Begränsningar och fortsatt forskning
Det externa benchmarkmaterialet är begränsat till fyra dokument från en samling. Referenstranskriptionerna har framställts av studenter, transkriptionsprinciperna gick endast delvis att rekonstruera och de inkluderade sidorna var inte markerade som slutgiltig ground truth. Resultaten måste därför tolkas som överensstämmelse med just denna granskade referens. Överlappningskontrollen var partiell, och varken Lions fullständiga tidigare exponering eller hela historiken bakom uppdelningen av träningsdata kunde rekonstrueras. Bootstrapintervallen är villkorade av de inkluderade sidorna och ska inte tolkas som intervall för hela populationen av historisk svensk handskrift.

Modellerna skiljer sig åt vad gäller förträning, arkitektur, bildförbehandling, tokenisering, avkodning och träningshistorik. Experimenten kontrollerar inte dessa faktorer oberoende av varandra, och träningsförfarandena utgör inte en ablationsstudie med likvärdig beräkningsinsats. Den slutliga Loghi-kontrollpunkten har dessutom den tidigare beskrivna begränsningen avseende optimerarens kontinuitet. Benchmarkmaterialet bygger på radbilder beskurna utifrån befintliga annoteringar och utvärderar därför inte helsidessegmentering eller läsordning.

En naturlig fortsättning vore att utvärdera båda modellerna på ytterligare oberoende transkriberade arkivsamlingar med dokumenterade transkriptionsprinciper, liksom att genomföra kontrollerade ablationsstudier av beskärningsgeometri, bildförbehandling och träningsförfarande. Det kvarstående batchberoendet skulle kunna undersökas i steget för särdragsextraktion. Det befintliga låsta resultatet bör hållas åtskilt från resultat som erhålls efter ytterligare anpassning av modellerna.

## 9. Slutsats
En svensk Loghi-HTR-modell som tränats från grunden på offentlig historisk handskrift uppnådde 9,98% CER vid intern validering. På ett separat tillhandahållet och granskat benchmarkmaterial från Svea hovrätt uppnådde den 32,70% CER, jämfört med 18,42% för Swedish Lion Libre. Skillnaden gick i samma riktning på samtliga inkluderade dokument och sidor. Vid vidare undersökning identifierades en tendens till för korta prediktioner och batchberoende inferens hos Loghi, medan de testade förändringarna av beam-bredd och minsta bildbredd inte förklarade huvuddelen av prestandaskillnaden.

Studien fastställer inte orsaken till skillnaden eller att en viss arkitektur generellt är överlägsen en annan. Den etablerar en uppmätt jämförelse under dokumenterade förhållanden och bevarar en redogörelse för begränsningarna och de förklaringar som prövats. Detta är särskilt viktigt när ytterligare experiment genomförs på samma benchmarkmaterial.

## Data, kod och reproducerbarhet
ArchiveTrust HTR:s kodförråd [7](#ref-7) innehåller träningsrapporter, benchmarkprotokoll, urvalsbeslut, manifest, primära utvärderingsrapporter och sekundära diagnostiska rapporter. Det låsta benchmarkmaterialet har identifieraren `svea-hovratt-2026-09-primary-v2`, och den primära körningen identifieras som `svea-hovratt-v2-primary-20260927T102311Z`. Den slutliga Loghi-kontrollpunkten, tokeniseraren, konfigurationen och proveniensmanifestet finns arkiverade med projektets modellrelease [8](#ref-8). För primärkörningen har kodrevision, modellidentiteter, hashvärden för indata och hashvärden för prediktioner dokumenterats. Ursprungliga externa bilder och härledda radbilder ingår inte i den ordinarie Git-historiken. Villkor för vidare distribution och tillgång för sakkunniggranskare behöver bekräftas med berörda dataleverantörer före inskickning. Även kodförrådets och modellreleasens tillgänglighet bör verifieras före publicering.

## Tack och författarnas bidrag (utkast)
Anders Hast bidrog till forskningsinriktningen och tillhandahöll det externa materialet från Svea hovrätt. Träningsmaterialet och jämförelsemodellen tillgängliggjordes genom Riksarkivet och dess samarbetspartner. Loghi-verktygen möjliggjorde de alternativa träningsexperimenten. Arbetet som beskrivs i detta manuskript omfattar experimentdesign, implementation, modellträning, granskning av referensmaterial och konstruktion av benchmarkmaterial, jämförande utvärdering, statistisk analys och diagnostiska undersökningar. AI-baserade kodassistenter användes vid implementation, granskning och orkestrering av experiment. AI-stöd har även använts vid utarbetandet av detta manuskriptutkast. Den slutliga författarlistan och redogörelsen för författarnas bidrag, inklusive bidrag från andra forskare och historiker, ska överenskommas av samtliga författare före inskickning. Alla författare behöver verifiera de rapporterade metoderna och resultaten samt godkänna det slutliga manuskriptet.

## Referenser

<a id="ref-1"></a>
1. J. A. Sánchez, V. Romero, A. H. Toselli, M. Villegas and E. Vidal. A set of benchmarks for handwritten text recognition on historical documents. *Pattern Recognition*, 94:122–134, 2019. <https://doi.org/10.1016/j.patcog.2019.05.025>.

<a id="ref-2"></a>
2. R. van Koert, S. Klut, T. Koornstra, M. Maas and L. Peters. Loghi: An end-to-end framework for making historical documents machine-readable. In *Document Analysis and Recognition – ICDAR 2024 Workshops*, 2024. <https://doi.org/10.1007/978-3-031-70645-5_6>.

<a id="ref-3"></a>
3. A. Graves, S. Fernández, F. Gomez and J. Schmidhuber. Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. In *Proceedings of ICML*, 2006. <https://doi.org/10.1145/1143844.1143891>.

<a id="ref-4"></a>
4. M. Li et al. TrOCR: Transformer-based optical character recognition with pre-trained models. *Proceedings of the AAAI Conference on Artificial Intelligence*, 37(11):13094–13102, 2023. <https://doi.org/10.1609/aaai.v37i11.26538>.

<a id="ref-5"></a>
5. Riksarkivet. Swedish Lion Libre: historical Swedish handwriting recognition model. Modellkort, revision `aa79fcb`, hämtad november 2026. <https://huggingface.co/Riksarkivet/trocr-base-handwritten-hist-swe-2>.

<a id="ref-6"></a>
6. Riksarkivet. Training data for Swedish Lion Libre. Datasamling, Hugging Face, hämtad november 2026. <https://huggingface.co/collections/Riksarkivet/training-data-for-swedish-lion-libre>.

<a id="ref-7"></a>
7. ArchiveTrust HTR. Projektrapport, träningsrapporter, benchmarkprotokoll och primära utvärderingsartefakter. GitHub-kodförråd, dokumentation daterad september 2026. <https://github.com/hypergeek-dev/ArchiveTrust_HCR>.

<a id="ref-8"></a>
8. ArchiveTrust HTR. Loghi Swedish scratch model, Experiment 2, epoch 7. Modellrelease, 2026. <https://github.com/hypergeek-dev/ArchiveTrust_HCR/releases/tag/model-loghi-swedish-scratch-exp2-epoch7>.
