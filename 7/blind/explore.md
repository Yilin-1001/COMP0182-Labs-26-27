# Explore phase flow

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 40, "rankSpacing": 45}}}%%
flowchart TD
    START(["Start"]) --> SPIN["Spin in place<br/>build initial map"]
    SPIN --> TOP{{"Loop top"}}

    TOP --> Q0{"3 entrances confirmed<br/>or 900 s timeout?"}
    Q0 -- yes --> EXJ
    Q0 -- no --> Q1{"Marker sighted<br/>but not confirmed?"}

    Q1 -- yes --> CONFIRM["Confirm entrance<br/>drive to entrance pose, read 3 frames<br/>store fruit → entrance"]
    CONFIRM --> LOOP

    Q1 -- no --> Q2{"Room not yet<br/>looked into?"}
    Q2 -- yes --> LOOK["Room look<br/>goal: view point outside its door"]
    Q2 -- no --> Q3{"Unseen wall left?"}
    Q3 -- yes --> NET["Safety net<br/>goal: point seeing most new wall"]
    Q3 -- no --> EXJ

    LOOK --> NAV["Navigate to goal<br/>marker detection runs in background"]
    NET --> NAV

    NAV -- new marker sighted --> LOOP
    NAV -- arrived --> ARR["Mark room as inspected<br/>dwell 1 s"]
    ARR --> LOOP
    NAV -- failed --> FAILH["Blacklist the point<br/>failure count +1"]
    FAILH --> Q4{"6 failures in a row?"}
    Q4 -- no --> LOOP
    Q4 -- yes --> EXJ

    LOOP(("↺")) == loop back ==> TOP

    EXJ(["Exit loop"]) --> EX{"All 3 entrances<br/>confirmed?"}
    EX -- yes --> NAME["Name rooms room_1..3"]
    NAME --> DONE(["Go to PARK"])
    EX -- no --> FAIL(["FAIL<br/>MissionError"])

    classDef action fill:#1f3a5f,stroke:#5b9bd5,color:#ffffff;
    classDef decide fill:#2b2b2b,stroke:#c9a227,color:#ffffff;
    classDef loop fill:#333333,stroke:#888888,color:#ffffff;
    classDef exit fill:#4a3b1a,stroke:#c9a227,color:#ffffff;
    classDef good fill:#1e4d2b,stroke:#4caf50,color:#ffffff;
    classDef bad fill:#5c1f1f,stroke:#e57373,color:#ffffff;

    class SPIN,CONFIRM,LOOK,NET,NAV,ARR,FAILH,NAME action;
    class TOP,Q0,Q1,Q2,Q3,Q4,EX decide;
    class LOOP loop;
    class EXJ exit;
    class START,DONE good;
    class FAIL bad;
```
