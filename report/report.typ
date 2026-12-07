#import "generated.typ": *

#let repo = "https://github.com/ziadelidrissi5-ai/bitcoin-engines"
#let app = "https://ziadelidrissi5-ai.github.io/bitcoin-engines/"

#set document(title: "Deux moteurs de calcul pour Bitcoin", author: "Ziad El Idrissi")
#set page(paper: "a4", margin: (x: 2.1cm, top: 2cm, bottom: 2cm),
  numbering: "1 / 1",
  header: context { if counter(page).get().first() > 1 [
    #set text(8pt, fill: rgb("#4a5568"))
    Majeure FinTech — Deux moteurs de calcul pour Bitcoin #h(1fr) Ziad El Idrissi
  ] })
#set text(lang: "fr", size: 10pt, font: "New Computer Modern")
#set par(justify: true, leading: 0.58em, spacing: 0.75em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.1em, below: 0.6em, text(12pt, fill: rgb("#0f2340"), it))
#show heading.where(level: 2): it => block(above: 0.9em, below: 0.5em, text(10.5pt, fill: rgb("#0f2340"), it))
#show link: set text(fill: rgb("#1b4f9c"))
#set table(inset: (x: 4pt, y: 2.6pt))
#show table: set text(8pt)
#show figure.caption: set text(8.5pt)
#set math.equation(numbering: none)

#show figure.where(kind: table): set figure.caption(position: top)

// ------------------------------------------------------------------ title
#align(center)[
  #text(8.5pt, fill: rgb("#4a5568"))[MAJEURE FINTECH — PROJET DE PROGRAMMATION SCIENTIFIQUE]
  #v(2pt)
  #text(17pt, weight: "bold", fill: rgb("#0f2340"))[Deux moteurs de calcul pour Bitcoin]
  #v(-2pt)
  #text(11pt)[Cagnotte critique d'une double dépense et minage égoïste optimal]
  #v(2pt)
  Ziad El Idrissi — décembre 2026
]

#block(fill: rgb("#f1f4f8"), inset: 8pt, radius: 4pt, width: 100%)[
  #set text(9pt)
  *Application en ligne (les deux moteurs, sans installation) :* #link(app) \
  *Dépôt GitHub (code, tests, expériences, données, rapport) :* #link(repo) \
  *Version :* résultats produits par le commit #raw(commit) ; version rendue : tag Git `v1.0`.
  Python #pyver, NumPy #npver, SciPy #spver ; navigateur : Pyodide 0.26.4.
]

*Résumé.* Nous avons programmé deux moteurs. Le premier implémente l'Algorithme 1 de Grunspan et Pérez-Marco [1] : il calcule la cagnotte critique $v^*(q,z)$ au-delà de laquelle une double dépense unique rapporte en moyenne plus que le minage honnête, avec une borne d'erreur de troncature. Le second implémente l'Algorithme 1 de Sapirshtein, Sompolinsky et Zohar [2] : il calcule une politique de minage égoïste $epsilon$-optimale, son revenu relatif et un encadrement de l'optimum. Les deux moteurs, en Python, tournent tels quels dans le navigateur grâce à Pyodide. Nous retrouvons les #ds_t1_n valeurs du tableau 1 de [1] et les quatre valeurs $epsilon$-OPT du tableau 2 de [2] à la précision publiée.

= Introduction et problématique

Le protocole Bitcoin suppose qu'un mineur minoritaire n'a pas intérêt à dévier. Deux questions précisent cette hypothèse. (i) Un commerçant attend $z$ confirmations : à partir de quel montant une *double dépense* devient-elle plus rentable que le minage honnête pour un attaquant de part $q < 1 slash 2$ ? (ii) Sans aucune transaction à annuler, un mineur de part $alpha$ peut-il augmenter durablement sa part des blocs acceptés en retenant et en publiant stratégiquement ses blocs (*selfish mining*) ? Le projet consiste à traduire les deux articles de référence en programmes vérifiables, à contrôler leurs approximations numériques et à rendre les calculs accessibles en ligne.

= Les deux modèles mathématiques

== Double dépense : le jeu HT4($eta$) [1, §2]

L'état $(a,h) in NN^2$ compte les blocs de la branche secrète et les blocs honnêtes depuis le paiement ; la partie part de $(0,0)$. Trois actions sont possibles : *Toss* (toujours disponible, récompense 0, mène à $(a+1,h)$ avec probabilité $q$ et à $(a,h+1)$ avec probabilité $p=1-q$) ; *Crush* (disponible si et seulement si $a > h >= z$, récompense 1, fin) ; *Abandon* (toujours disponible, récompense $-eta a$, fin). Le paiement est l'unité de valeur et $eta = 1 slash v$ est le coût d'un bloc abandonné. Par l'identité de Wald, le revenu net d'une stratégie $sigma$ comparé au minage honnête vaut $v P_sigma ("succès") - E_sigma [L]$, où $L$ est le nombre de blocs abandonnés (lemme 2.2) : le coût du minage disparaît, sauf pour les blocs perdus. La cagnotte critique est $v^* = inf_sigma E_sigma [L] slash P_sigma ("succès")$, et un montant est rentable si et seulement si $v > v^*$ (prop. 2.5). $F(eta)$ est le meilleur gain $P - eta L$ des stratégies *dont la première action est Toss* : sans cette contrainte, abandonner en $(0,0)$ ne coûte rien et le supremum serait toujours positif.

== Minage égoïste : le processus de décision de [2, §2]

Chaque transition correspond à la création d'un bloc. L'état $(a,h,"fork")$ contient les longueurs des branches de l'attaquant et du réseau honnête depuis le dernier bloc commun, et $"fork" in {"irrelevant", "relevant", "active"}$ indique si le dernier bloc est honnête (un *match* est alors possible) et si le réseau est déjà scindé. Les actions sont : *adopt* (toujours possible, récompense $(0,h)$, retour à la loi initiale), *override* ($a > h$, publie $h+1$ blocs, récompense $(h+1,0)$), *match* ($"fork" = "relevant"$, $a >= h$, publie $h$ blocs : une fraction $gamma$ de la puissance honnête mine alors sur la branche de l'attaquant) et *wait*. En état *active*, *wait* suit les mêmes trois transitions qu'un *match* : $alpha$ vers $(a+1,h,"active")$, $gamma(1-alpha)$ vers $(a-h,1,"relevant")$ avec récompense $(h,0)$, $(1-gamma)(1-alpha)$ vers $(a,h+1,"relevant")$. L'objectif est le *ratio des récompenses cumulées*
$ "REV"(pi) = E [ liminf_(T -> oo) (sum_(t<=T) r^1_t) / (sum_(t<=T) (r^1_t + r^2_t)) ] , $
et non la moyenne des ratios instantanés. Pour une politique stationnaire, nous le calculons comme $"REV" = (mu dot r^1) slash (mu dot (r^1 + r^2))$, où $mu$ est la loi stationnaire de la chaîne induite (théorème ergodique / renouvellement).

== Différences entre les deux problèmes

#table(columns: (auto, 1fr, 1fr), stroke: none, align: left,
  table.hline(stroke: 0.8pt),
  [], [*Double dépense [1]*], [*Minage égoïste [2]*],
  table.hline(stroke: 0.4pt),
  [Horizon], [une attaque unique, qui se termine (état absorbant)], [politique permanente, critère de moyenne à long terme],
  [Objectif], [signe d'une espérance $v P - E[L]$ ; seuil sur le montant $v$], [ratio de deux moyennes à long terme],
  [Paramètres], [$q$, $z$ (confirmations), montant $v$ ; pas de $gamma$], [$alpha$, $gamma$ (connectivité réseau) ; pas de paiement],
  [Référence], [minage honnête pendant la même durée (Wald)], [revenu $alpha$ du minage honnête],
  [Sortie], [cagnotte critique $v^*$ (en récompenses de bloc)], [politique et revenu relatif $hat(rho)$ (sans unité)],
  [Technique], [induction rétrograde + Dinkelbach], [bissection sur $rho$ + MDP à récompense moyenne],
  table.hline(stroke: 0.8pt),
)

Les deux problèmes ont en commun un *objectif fractionnaire* qu'on linéarise par un paramètre : $P - eta L$ pour [1], $(1-rho) r^1 - rho r^2$ pour [2]. [1] met à jour le paramètre par Newton–Dinkelbach ($theta <- P slash L$) ; [2] procède par dichotomie. Aucun des deux modèles ne tient compte des délais de propagation ni de l'ajustement de difficulté. Dans [2], c'est justement cet ajustement qui donne au revenu relatif son sens économique : une fois la difficulté réajustée, la part des blocs acceptés est proportionnelle au revenu par unité de temps.

= Méthodes numériques

== Moteur 1 : Algorithme 1 de [1]

*Induction rétrograde.* À l'horizon $n$, les stratégies s'arrêtent au plus tard sur l'antidiagonale $a+h=n$ : valeur 1 si Crush y est disponible, $-theta a$ sinon. Pour $a+h<n$, la valeur est le maximum de Crush (1, si disponible), Abandon ($-theta a$) et Toss ($q V(a+1,h) + p V(a,h+1)$). En cas d'égalité entre Toss et Abandon, on choisit Toss (règle de [1, §3]). Crush, de valeur 1 maximale, est toujours choisi quand il est disponible. Deux récurrences parallèles calculent la probabilité de succès $P$ et l'espérance $L$ des blocs abandonnés de la stratégie retenue. En $(0,0)$, on impose Toss : $F_n = q V(1,0) + p V(0,1)$. Le calcul est vectorisé antidiagonale par antidiagonale (NumPy) : temps $O(n^2)$, mémoire $O(n)$.

*Dinkelbach et doublement d'horizon.* On part de $n = 4z+20$ et $theta = 0$. La boucle interne répète une induction à $theta'$ puis $theta <- P slash L$. En arithmétique exacte, $theta_k$ croît et atteint $eta_n$ en un nombre fini de pas (lemme 4.2). En flottant, on s'arrête dès que $theta <= (1+10^(-15)) theta'$, c'est-à-dire quand l'augmentation relative est de l'ordre de quelques ulp, comme dans [1, §4]. Un garde-fou de 200 itérations est prévu ; il n'a jamais été atteint. On calcule ensuite
$ beta = ((1 + n theta) epsilon_n) / (q (p-q) theta), quad epsilon_n = lambda^(1 slash 2) (4 p q)^(n slash 2), quad lambda = q slash p , $
et l'on double $n$ *en conservant* $theta$ tant que $beta > delta$. En arithmétique exacte, $v_n slash (1 + beta) <= v^* <= v_n$ (prop. 3.2). Un dépassement du plafond d'horizon ou du budget de temps renvoie un résultat marqué *incomplet* : l'encadrement reste valide, mais il est plus large que $delta$.

*Trois sources d'erreur, traitées séparément.* (1) La *troncature* est bornée par $beta$. (2) L'*arrêt de la boucle interne* est contrôlé par l'écart relatif final $(theta - theta') slash theta$ et le résidu $F_n (theta')$, tous deux affichés et exportés (ils valent 0 et $tilde 10^(-17)$ sur les cas de référence). (3) L'*arrondi* n'est pas certifié. Nous l'avons mesuré en refaisant le calcul à horizon fixé en arithmétique à 50 chiffres (mpmath) : l'écart relatif maximal est #ds_round_max (@tab-round), soit 1 à 2 ulp. C'est pourquoi l'interface affiche au plus $floor(-log_(10) beta)$ chiffres significatifs « certifiés par $beta$ » et refuse $delta < 10^(-14)$.

== Moteur 2 : Algorithme 1 de [2]

*Linéarisation.* Pour $rho in [0,1]$, le MDP $M_rho$ reçoit la récompense $w_rho = (1-rho) r^1 - rho r^2$. Sa valeur optimale $v^*_rho$ (récompense moyenne) décroît avec $rho$ et s'annule au revenu optimal (prop. 2 de [2]). Une dichotomie sur $[0,1]$, arrêtée quand l'intervalle est inférieur à $epsilon slash 8$, fournit $rho$ et une politique $epsilon$-optimale.

*Troncature et bornes.* Le MDP *sous-payé* $M^T_rho$ n'autorise que *adopt* lorsque $max(a,h) = T = L_max$ : il donne une borne inférieure. Le MDP *sur-payé* $N^T_rho$ remplace la récompense de ces états par une majoration en forme close du gain futur (éq. 7 et 28 de [2]). Résolu en $rho' = max(rho_"bas" - epsilon slash 4, 0)$, il donne la borne supérieure $rho' + 2(u + epsilon')$ (prop. 5). Nous rapportons trois nombres : la borne inférieure $rho - epsilon$ de [2], la borne supérieure, et $hat(rho)$, *revenu exact de la politique retournée*. Ce dernier est calculé par un système linéaire creux sur la loi stationnaire ; une politique tronquée étant admissible dans le modèle non tronqué, $hat(rho)$ est un revenu effectivement atteignable.

*Correction d'une formule.* Pour un état tronqué où $h > a$, [2] borne le gain conditionnellement au retour sur la diagonale en prenant $(h-a) slash (1-2 alpha)$ comme point de rencontre $a_0$. Or une marche de dérive $1 - 2 alpha$ vers le bas, conditionnée à remonter de $h - a$, se comporte comme la marche de probabilités échangées (transformée de Doob) : elle met en moyenne $(h-a) slash (1-2alpha)$ pas, dont $(h-a)(1-alpha) slash (1-2alpha)$ blocs de l'attaquant. D'où $a_0 = a + (h-a)(1-alpha) slash (1-2alpha) >= h$, valeur plus grande que celle de [2], qui peut donc sous-estimer la majoration. Nous utilisons la formule corrigée par défaut ; la version publiée reste disponible. Sur les cas du @tab-sm-repro, les deux variantes donnent des bornes identiques à #overpay_maxdiff près : le MDP sur-payé optimal n'y exploite pas les états $h = T > a$, et la correction ne change aucune conclusion ici. Elle importe surtout pour la validité de la borne.

*Solveur.* Nous avons écrit une itération de valeur relative vectorisée, avec transformation d'apériodicité ($tau = 0.9$) et démarrage à chaud d'un pas de dichotomie au suivant. Elle s'arrête quand $"span"(T h - h) < "tol"$ ; le gain optimal est alors compris entre $min (T h - h)$ et $max (T h - h)$, ce qui donne un signe sûr pour la dichotomie. Seuls les états atteignables depuis l'état initial sont conservés (environ $3 (T+1)^2 slash 2$).

*Pourquoi [2] plutôt que PTO [3].* La méthode PTO de Bar-Zur et al. est plus rapide sur des modèles plus riches, mais son paramètre $H$ ne fournit pas d'encadrement explicite ([3, §6.3]). La construction de [2] donne des bornes inférieure et supérieure calculables et un tableau publié directement comparable : c'était, pour le modèle Bitcoin seul, le meilleur compromis entre fidélité, contrôle d'erreur et coût.

= Architecture logicielle

Le dépôt sépare le calcul scientifique (`engines/`, NumPy et SciPy seulement), l'interface (`index.html`, `web/`), les tests (`tests/`), les expériences (`experiments/`), les données produites (`results/`, CSV et JSON) et le rapport (`report/`). L'application est un site statique hébergé sur GitHub Pages. Un *Web Worker* charge Pyodide (CPython compilé en WebAssembly) ainsi que NumPy et SciPy, télécharge les fichiers `engines/*.py` du dépôt et les exécute sans modification. Il n'y a donc pas de serveur de calcul ni de seconde implémentation à maintenir, et le bouton *Cancel* interrompt un calcul en terminant le worker. Chaque export (JSON ou CSV) contient les paramètres, les réglages numériques, les diagnostics, la version du moteur et celle du runtime. Le script `check_web_parity.py` recalcule localement les fichiers exportés depuis le site : sur #web_n_fields champs comparés, #web_n_ident sont identiques bit à bit, et les autres diffèrent d'un ulp ($hat(rho)$, issu de deux versions de SciPy).

= Tests et validation

La commande `python -m pytest` exécute 71 tests (environ 75 s) :
- *domaines d'entrée* : $q in.not (0, 1 slash 2)$, $z$ non entier, $delta <= 0$, $alpha in.not (0, 1 slash 2)$, $gamma in.not [0,1]$, $L_max < 3$, NaN… ;
- *conditions terminales du moteur 1* : sur $a+h=n$, Crush si et seulement si $a > h >= z$, Abandon sinon ; Toss en $(0,0)$ ; comparaison de $F_n (theta)$ à une *énumération exhaustive* des $2^(12)$ stratégies déterministes pour $n = 5$, $z = 1$ ; convexité et décroissance de $F_n$ ; valeur $eta_64 approx 0,2007874$ de la figure 2 de [1] ;
- *moteur 2* : somme des probabilités de transition égale à 1 pour chaque couple état–action admissible ; admissibilité de *override*, *match* et de la troncature ; la politique calculée n'utilise que des actions admissibles ; *minage honnête $->$ revenu exactement $alpha$* (12 couples, à $10^(-12)$) ; SM1 évalué dans le MDP $->$ formule close d'Eyal–Sirer quand $L_max$ grandit ; borne supérieure $>= hat(rho) >=$ borne inférieure ; $hat(rho) <= alpha slash (1 - alpha)$ (prop. 1 de [2]) ;
- *non-régression* : les #ds_t1_n valeurs du tableau 1 de [1] (dont $16 slash 9$ et $49,25125628$ cités dans le texte) et les 4 valeurs du tableau 2 de [2].

Un seul test a d'abord échoué, et pour une raison instructive : SM1 tronqué à $T = 140$ s'écartait de $2 dot 10^(-4)$ de la formule d'Eyal–Sirer pour $alpha = 0,4$. L’étude du @tab-sm1 (annexe) montre qu'il s'agit uniquement de la troncature : SM1 reste longtemps en avance de 2 blocs, $a$ atteint $T$ et l'adoption forcée fait perdre la branche. L'écart décroît géométriquement en $T$, et d'autant plus lentement que $alpha$ est proche de $1 slash 2$. Nous avons gardé ce cas avec $T = 260$ plutôt que d'élargir la tolérance.

#figure(tab_ds_repro, caption: [Moteur 1 — les trois valeurs de référence demandées ($delta = 10^(-6)$). La valeur publiée (arrondie à 7 chiffres) est dans l'encadrement à la précision de son arrondi. Les #ds_t1_ok/#ds_t1_n entrées du tableau 1 de [1] sont reproduites à $delta = 10^(-10)$ (fichier `ds_reproduction_table1.csv`).]) <tab-ds-repro>

#figure(tab_sm_repro, caption: [Moteur 2 — reproduction du tableau 2 de [2] ($gamma = 0$, $T = 95$, $epsilon = epsilon' = 10^(-5)$, réglages identiques). La colonne SM1 de [2] correspond à la formule close d'Eyal–Sirer. Les quatre valeurs $epsilon$-OPT sont retrouvées à 5 décimales.]) <tab-sm-repro>

= Résultats expérimentaux et interprétation économique

== Double dépense : 12 cas, $delta = 10^(-6)$

#figure(tab_ds_explo, caption: [Cagnotte critique $v^*$ en récompenses de bloc ; horizon final $n$ et nombre total d'inductions. Chaque cas prend au plus #ds_explo_maxtime ms.]) <tab-ds-explo>

#figure(image("../results/figures/ds_critical_payment_vs_q.png", width: 84%), caption: [$v^*(q)$ en échelle logarithmique pour $z in {1,3,6}$ ; points : les 12 cas du @tab-ds-explo.]) <fig-ds-curve>

$v^*$ décroît fortement avec $q$ et croît avec $z$, d'autant plus vite que $q$ est petit. Pour $q = 0,1$, passer de 1 à 6 confirmations multiplie la cagnotte critique par plus de 600 (de 4,26 à 2706 récompenses, soit environ 8~500 BTC avec $B = 3,125$) : contre un petit mineur, six confirmations protègent largement. Pour $q = 0,4$, en revanche, six confirmations ne protègent qu'en dessous de 5,69 récompenses (environ 17,8 BTC) : face à un mineur important, attendre plus de blocs ne suffit plus, et le délai à exiger devrait dépendre à la fois du montant et de la concentration de la puissance de calcul. La stratégie optimale (@fig-strat, annexe) abandonne dès que le retard dépasse un seuil qui croît avec le temps, comme le décrit [1, §5]. Le diagnostic $P$ montre aussi que la stratégie critique *échoue le plus souvent* : pour $q = 0,3$ et $z = 3$, $P approx 0,081$ et $L approx 0,40$. L'attaque est rentable par l'espérance, pas parce qu'elle réussit souvent.

== Minage égoïste : 12 couples ($L_max = 80$, $epsilon = 10^(-5)$)

#figure(tab_sm_explo, caption: [Revenu relatif optimal. « Encadrement » : [borne inf., borne sup.] de l'optimum du modèle. « Gain visible » : $hat(rho) - alpha$ dépasse la largeur de l'encadrement ; « honnête optimal » : $hat(rho) = alpha$ à $10^(-16)$ près.]) <tab-sm-explo>

#figure(image("../results/figures/sm_revenue_vs_alpha.png", width: 84%), caption: [$hat(rho)$ en fonction de $alpha$ pour $gamma in {0; 0,5; 1}$ ; tirets : minage honnête ; pointillés : SM1.]) <fig-sm-rev>

Trois régimes apparaissent. (i) Pour $gamma = 0$, le minage honnête est optimal jusqu'à $alpha = 0,3$ inclus : l'algorithme retrouve exactement $hat(rho) = alpha$. L'écart à $alpha$ ($tilde 10^(-17)$) est bien plus petit que la largeur de l'encadrement ($tilde 5 dot 10^(-5)$) : ce n'est pas un gain. À $alpha = 0,4$, le gain est net (+0,0886). (ii) Pour $gamma = 1$, l'optimum vaut $alpha slash (1-alpha)$ à $10^(-13)$ près, la borne de la proposition 1 de [2], atteinte quand chaque bloc de l'attaquant annule un bloc honnête. (iii) Pour $gamma = 0,5$, la déviation devient rentable entre 0,2 et 0,3 ; à $alpha = 0,3$, l'optimum coïncide avec SM1, puis s'en éloigne nettement à $alpha = 0,4$ (0,5725 contre 0,5256). Économiquement, un mineur de 40 % qui contrôle bien sa propagation ($gamma = 0,5$) capte 57 % des blocs, soit 43 % de revenu en plus après ajustement de la difficulté. Les autres mineurs perdent la même part : la déviation est rentable sans être destructive à court terme, ce qui rend la concentration de puissance de calcul auto-renforçante. La carte de politique (@fig-policy, annexe) montre les mécanismes : *match* systématique en état *relevant* quand $a >= h$, *override* dès que l'avance tombe à un bloc, *adopt* dès que le retard devient trop grand.

= Étude de stabilité

*Moteur 1.* Sur trois cas, nous avons fait croître l'horizon à $delta$ fixé, puis resserré $delta$ de $10^(-4)$ à $10^(-14)$ avec deux règles d'arrêt interne ($10^(-15)$ et $10^(-9)$). La borne $beta$ est très pessimiste : pour $q = 0,3$ et $z = 3$, $v_n$ est déjà exact au dernier bit à $n = 128$, alors que $beta approx 10^(-2)$ (@fig-ds-stab, annexe). La valeur ne change pas quand on resserre $delta$ ; seul le coût augmente, d'un facteur 4 par doublement, en $O(n^2)$. Relâcher l'arrêt interne à $10^(-9)$ économise une induction sans modifier aucun chiffre affiché. Pour $q = 0,45$, il faut $n = 5632$ pour $delta = 10^(-6)$ et $n = 11264$ à $delta = 10^(-10)$ (comme le tableau 2 de [1]), ce qui illustre la croissance en $log(1 slash delta) slash (1-2q)^2$.

#figure(tab_ds_stab, caption: [Moteur 1 — stabilité en $delta$ (et donc en horizon) et en tolérance interne. Référence $v^*_"réf"$ : $delta = 10^(-14)$.]) <tab-ds-stab>

*Moteur 2.* Le @tab-sm-stab fait varier $L_max in {40, 80, 120}$ et $epsilon in {10^(-3), ..., 10^(-6)}$ pour deux couples. Pour $(0,35 ; 0,5)$, $hat(rho)$ est stable à $10^(-10)$ dès $L_max = 40$, et l'encadrement se resserre de $10^(-4)$ à $2 dot 10^(-5)$. Pour $(0,4 ; 0)$, la troncature pèse davantage : $hat(rho)$ passe de 0,48821 à 0,48864 puis 0,48867, et l'écart entre $hat(rho)$ et la borne supérieure tombe de $2,8 dot 10^(-3)$ à $5 dot 10^(-5)$. Le quatrième chiffre n'est donc sûr qu'à partir de $L_max approx 80$. Quand $epsilon$ diminue, $hat(rho)$ ne bouge pas mais *la politique change*, pour $(0,35 ; 0,5)$, *sur quelques centaines d'états* (sur environ 6 700) : ce sont des états quasi indifférents ou rarement visités. Il faut lire la carte comme *une* politique optimale, et non comme *la* politique optimale.

= Précision, performances et limites

*Performances* (Apple M1 Pro, un cœur). Moteur 1 : au plus 0,11 s pour les 30 cas du tableau 1 de [1] ($q <= 0,4$, $delta = 10^(-10)$) et environ 1 s pour $q = 0,45$ ; dans le navigateur, 2 à 4 fois plus lent. Moteur 2 : environ 1 s pour $L_max = 40$, 10 s pour 80 et 45 s pour 120 ; le coût croît comme $L_max^2 times$ le nombre d'itérations, et ce nombre augmente quand $alpha -> 1 slash 2$. Le site limite $L_max$ à 80.

*Limites.* (1) Aucun des deux calculs n'est certifié en arithmétique d'intervalles : $beta$ ne borne que la troncature, et les bornes de [2] supposent des valeurs de MDP exactes à la tolérance près. (2) Domaine testé du moteur 1 : $0,01 <= q <= 0,48$ et $1 <= z <= 10$ ; au-delà, l'horizon nécessaire explose quand $q -> 1 slash 2$, et le calcul est alors interrompu et signalé incomplet. (3) Les résultats du moteur 2 portent sur le modèle tronqué ; près de $alpha = 0,5$, l'écart entre les bornes devient visible (voir [2]). (4) La politique n'est pas unique (§7). (5) Les modèles ignorent la latence, les blocs orphelins et l'ajustement de difficulté [1, 2].

= Conclusion

Les deux moteurs reproduisent les références à la précision publiée, séparent explicitement troncature, arrêt d'itération et arrondi, et s'exécutent à l'identique en local et dans le navigateur. Leur rapprochement éclaire la sécurité de Bitcoin : face à un mineur de 30 à 40 % de la puissance de calcul, six confirmations ne protègent que les paiements inférieurs à 6 à 20 récompenses de bloc, et ce même mineur peut augmenter durablement sa part des blocs sans aucune double dépense. Deux prolongements seraient utiles : certifier les calculs en arithmétique d'intervalles (bissection sur le signe de $F_n$, comme le suggère [1]) et comparer avec PTO [3] sur des modèles plus riches.

#heading(numbering: none)[Références]
#set text(9pt)
[1] C. Grunspan, R. Pérez-Marco. _Computing the critical payment of a double spend in a few backward inductions._ Zenodo, version v2, 24 nov. 2026. doi:10.5281/zenodo.24507474. \
[2] A. Sapirshtein, Y. Sompolinsky, A. Zohar. _Optimal Selfish Mining Strategies in Bitcoin._ Financial Cryptography 2016, LNCS 9603, p. 515–532 ; arXiv:1507.06183. \
[3] R. Bar-Zur, I. Eyal, A. Tamar. _Efficient MDP Analysis for Selfish-Mining in Blockchains._ AFT 2020, p. 113–131. doi:10.1145/3419614.3423264. \
[4] GitHub Docs. _What is GitHub Pages?_ docs.github.com/pages. \
[5] I. Eyal, E. G. Sirer. _Majority is not enough: Bitcoin mining is vulnerable._ Financial Cryptography 2014 (formule close de SM1). \
[6] W. Dinkelbach. _On nonlinear fractional programming._ Management Science 13 (1967), 492–498.

*Déclaration d'usage d'outils d'IA et réutilisation de code.* Un assistant de programmation (Claude, Anthropic) a aidé à écrire le code, les tests, l'interface et une première version de ce rapport. Les algorithmes ont été relus ligne à ligne face aux articles ; chaque nombre cité provient des scripts de `experiments/`, et les tests comme les reproductions ont été exécutés et vérifiés. Aucun code tiers n'est copié : le code complémentaire de [1] n'a servi qu'à comparer des résultats, et celui de [3] n'a pas été utilisé.

#pagebreak()
#set text(10pt)
#heading(numbering: none)[Annexes]

#figure(tab_ds_round, caption: [Moteur 1 — erreur d'arrondi : même horizon, même algorithme, en binary64 et en 50 chiffres décimaux (mpmath).]) <tab-round>

#grid(columns: (1fr, 1.25fr), gutter: 10pt,
  [#figure(image("../results/figures/ds_strategy_q030_z3.png", width: 100%), caption: [Stratégie optimale tronquée, $q = 0,3$, $z = 3$.]) <fig-strat>],
  [#figure(image("../results/figures/ds_stability.png", width: 100%), caption: [Moteur 1 : $beta$ comparé à l'erreur réelle $v_n slash v^* - 1$, et coût par horizon.]) <fig-ds-stab>],
)

#figure(image("../results/figures/sm_policy_a40_g05.png", width: 80%), caption: [Politique optimale pour $alpha = 0,4$, $gamma = 0,5$ ($L_max = 80$), lue comme le tableau 3 de [2].]) <fig-policy>

#figure(tab_sm_stab, caption: [Moteur 2 — stabilité en $L_max$ ($epsilon = 10^(-5)$) puis en $epsilon$ ($L_max = 80$). « Actions modifiées » : états récurrents communs dont l'action diffère de la ligne précédente.]) <tab-sm-stab>

#figure(tab_sm1_trunc, caption: [Effet de la seule troncature sur SM1 : écart à la formule close d'Eyal–Sirer.]) <tab-sm1>

#par(justify: false)[*Reproductibilité.* `pip install -r requirements.txt`, puis `python -m pytest`, `python -m experiments.ds_experiments`, `python -m experiments.sm_experiments`, `python -m experiments.check_web_parity` et `python report/build.py`. Chaque fichier de `results/` contient les paramètres, les réglages, l'identifiant de commit, les versions des bibliothèques et les temps de calcul.]
