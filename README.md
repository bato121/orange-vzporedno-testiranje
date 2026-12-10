# Orange: testiranje modelov na vseh jedrih

Popravek za [Orange](https://orangedatamining.com/) 3.40 in 3.41 (Windows). Gradnik **Test and Score** z njim razdeli učenje in testiranje po foldih na vsa jedra procesorja. Rezultati ostanejo enaki kot brez popravka.

Primer z i7-10750H (6 jeder, 12 niti): Leave-one-out na heart_disease s tremi modeli traja 29,7 s na enem jedru in 5–7 s z vsemi jedri.

## Namestitev

1. Zapri Orange.
2. Razpakiraj zip kamorkoli, npr. na namizje.
3. Dvoklikni `namesti.bat`. Orange najde sam v `%LOCALAPPDATA%\Programs\Orange` ali `Program Files\Orange`. Če ga ne najde, vpiši pot do mape, kjer je `python.exe` (pri prenosni različici je to mapa `Orange` v razpakirani mapi).
4. Zaženi Orange.

Če je Orange nameščen za vse uporabnike (v `Program Files`), se izpiše, da so potrebne skrbniške pravice. V tem primeru z desnim klikom na `namesti.bat` izberi **Zaženi kot skrbnik**. Če pravic ni, program ne spremeni ničesar.

Brez `.bat`: `"<mapa Orange>\python.exe" namesti.py` (dodaj lahko `--pot "<mapa Orange>"`).

## Odstranitev

Zapri Orange in dvoklikni `odstrani.bat`. Originalne datoteke se vrnejo bajt za bajtom.

`namesti.bat --preveri` izpiše, ali je popravek nameščen.

**Posodobitev Orangea popravek povozi.** Po posodobitvi `namesti.bat` zaženi znova. Starejšo različico popravka program sam posodobi.

## Kaj se spremeni

Program ne kopira celih datotek. V obstoječe datoteke tvoje namestitve vnese le spremembe, zato deluje z vsemi jeziki Orangea. Pred spremembo vsako datoteko shrani kot `*.py.orig-vzporedno`. Če datoteke ne prepozna (druga različica Orangea), ne spremeni ničesar.

| Datoteka v `Lib\site-packages\Orange\` | Sprememba |
| --- | --- |
| `evaluation\testing.py` | Foldi in modeli se razdelijo med delovne procese (joblib/loky, že del Orangea). Kratka testiranja (pod ~2 s) ostanejo na enem jedru. Ob preklicu ali zaprtju Orangea se procesi takoj ugasnejo. Če se proces sesuje, se testiranje dokonča na enem jedru. |
| `data\domain.py` | Ena vrstica: popravek napake v Orangeu, zaradi katere je primerjava podatkovnih domen po prenosu med procesi lahko končala z `RecursionError`. |
| `widgets\evaluate\owtestandscore.py` | Ob odprtju Test and Score se delovni procesi zaženejo vnaprej, da prvo testiranje ne čaka nanje. |

Zunaj teh treh datotek in njihovih varnostnih kopij program ne spreminja ničesar. Ne potrebuje interneta in ne namešča dodatnih paketov.

## Ali so rezultati pravilni

Da. Vsak fold dobi iste učne in testne primere kot prej, rezultati pa se pred zlaganjem uredijo po foldu in modelu. Popravek vpliva samo na čas izvajanja. Napovedi in verjetnosti so bile pri preizkusih do zadnje decimalke enake kot v originalnem Orangeu, vseh 130 Orangeovih testov za testiranje modelov in Test and Score je uspešnih.

Vzporedno tečejo Cross validation, Leave-one-out, Random sampling in Cross validation by feature. Test on train data in Test on test data ostaneta na enem jedru.

## Nastavitve

Število procesov omejiš s spremenljivko okolja (v `cmd`), nato ponovno zaženi Orange:

```
setx ORANGE_N_JOBS 6     največ 6 procesov
setx ORANGE_N_JOBS 1     izklopi vzporednost
```

## Protivirusni programi in opozorila Windows

Paket ne vsebuje izvršljivih datotek (`.exe`, `.dll`), samo besedilne skripte, ki jih lahko prebereš. Kljub temu Windows ali protivirusni program lahko opozorita:

- **»Windows je zaščitil vaš računalnik« (SmartScreen)** se pokaže za `.bat`, prenesene z interneta. Ni znak virusa, temveč pomeni, da datoteka ni podpisana. Pred razpakiranjem lahko z desnim klikom na zip izbereš **Lastnosti** in obkljukaš **Odblokiraj**.
- **Preveri vsebino:** `namesti.bat` in `odstrani.bat` odpri v Beležnici (desni klik > Uredi). Sta kratki in samo poiščeta Orange ter zaženeta `namesti.py`. `namesti.py` je navaden Python, prav tako berljiv v Beležnici.
- **Preveri, da datoteke niso spremenjene:** primerjaj kontrolno vsoto z objavljeno v `SHA256SUMS.txt`:
  ```
  certutil -hashfile Orange-vzporedno-namestitev.zip SHA256
  ```
  ali v PowerShellu `Get-FileHash Orange-vzporedno-namestitev.zip`.
- Če protivirusni program datoteko vseeno označi, gre za lažni alarm hevristike (skripta spreminja datoteke Python). Pošlji jo v pregled proizvajalcu ali namesti brez `.bat`, kot je opisano zgoraj.

## Licenca

GPL-3.0 ali novejša, enako kot Orange. Glej `LICENSE`. Popravek ni uradni del Orangea in ga razvijalci Orangea ne podpirajo.
