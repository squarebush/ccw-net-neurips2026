// Numbers from Tables 1 and 2 of the paper (percent, mean over ten seeds, 95% interval).
window.CCW_DATA = {
  "aircraft": {
    "name": "Aircraft control",
    "concepts": [
      "Lead",
      "Lag",
      "Climb",
      "Dive"
    ],
    "evenSplit": 50.0,
    "models": [
      {
        "name": "CCW-Net (Ours)",
        "overall": 94.5,
        "overallInterval": 2.2,
        "rows": [
          {
            "combination": "Lead+Climb",
            "effect": [
              62.8,
              4.6,
              32.0,
              0.6
            ],
            "interval": [
              16.1,
              1.9,
              16.1,
              0.4
            ],
            "active": [
              "Lead",
              "Climb"
            ],
            "activeShare": 94.8,
            "activeInterval": 2.1
          },
          {
            "combination": "Lead+Dive",
            "effect": [
              69.2,
              5.4,
              1.0,
              24.4
            ],
            "interval": [
              15.7,
              2.9,
              0.5,
              16.0
            ],
            "active": [
              "Lead",
              "Dive"
            ],
            "activeShare": 93.6,
            "activeInterval": 3.3
          },
          {
            "combination": "Lag+Climb",
            "effect": [
              4.3,
              60.5,
              34.5,
              0.7
            ],
            "interval": [
              2.3,
              13.2,
              13.5,
              0.4
            ],
            "active": [
              "Lag",
              "Climb"
            ],
            "activeShare": 95.0,
            "activeInterval": 2.5
          },
          {
            "combination": "Lag+Dive",
            "effect": [
              4.9,
              67.8,
              1.1,
              26.2
            ],
            "interval": [
              2.4,
              13.0,
              0.6,
              13.3
            ],
            "active": [
              "Lag",
              "Dive"
            ],
            "activeShare": 94.0,
            "activeInterval": 2.6
          }
        ]
      },
      {
        "name": "CW-Net",
        "overall": 50.0,
        "overallInterval": 6.2,
        "rows": [
          {
            "combination": "Lead+Climb",
            "effect": [
              30.5,
              41.0,
              10.6,
              17.8
            ],
            "interval": [
              11.8,
              11.0,
              4.5,
              10.6
            ],
            "active": [
              "Lead",
              "Climb"
            ],
            "activeShare": 41.2,
            "activeInterval": 12.7
          },
          {
            "combination": "Lead+Dive",
            "effect": [
              25.2,
              31.4,
              17.3,
              26.0
            ],
            "interval": [
              11.2,
              8.6,
              6.6,
              9.8
            ],
            "active": [
              "Lead",
              "Dive"
            ],
            "activeShare": 51.3,
            "activeInterval": 6.3
          },
          {
            "combination": "Lag+Climb",
            "effect": [
              31.5,
              38.8,
              11.5,
              18.2
            ],
            "interval": [
              13.2,
              13.2,
              4.7,
              8.4
            ],
            "active": [
              "Lag",
              "Climb"
            ],
            "activeShare": 50.3,
            "activeInterval": 13.0
          },
          {
            "combination": "Lag+Dive",
            "effect": [
              26.1,
              28.2,
              18.3,
              27.4
            ],
            "interval": [
              13.1,
              9.2,
              6.5,
              8.5
            ],
            "active": [
              "Lag",
              "Dive"
            ],
            "activeShare": 55.6,
            "activeInterval": 14.1
          }
        ]
      }
    ]
  },
  "carracing": {
    "name": "CarRacing",
    "concepts": [
      "Straight",
      "Left",
      "Right"
    ],
    "evenSplit": 33.3,
    "models": [
      {
        "name": "CCW-Net (Ours)",
        "overall": 89.8,
        "overallInterval": 2.5,
        "rows": [
          {
            "combination": "Straight",
            "effect": [
              98.1,
              1.3,
              0.5
            ],
            "interval": [
              1.1,
              0.9,
              0.4
            ],
            "active": [
              "Straight"
            ],
            "activeShare": 98.1,
            "activeInterval": 1.1
          },
          {
            "combination": "Left",
            "effect": [
              25.2,
              74.5,
              0.3
            ],
            "interval": [
              7.0,
              7.0,
              0.2
            ],
            "active": [
              "Left"
            ],
            "activeShare": 74.5,
            "activeInterval": 7.0
          },
          {
            "combination": "Right",
            "effect": [
              23.5,
              0.7,
              75.8
            ],
            "interval": [
              5.8,
              0.4,
              5.8
            ],
            "active": [
              "Right"
            ],
            "activeShare": 75.8,
            "activeInterval": 5.8
          }
        ]
      },
      {
        "name": "CW-Net",
        "overall": 33.1,
        "overallInterval": 1.6,
        "rows": [
          {
            "combination": "Straight",
            "effect": [
              33.2,
              37.4,
              29.4
            ],
            "interval": [
              1.7,
              7.4,
              6.8
            ],
            "active": [
              "Straight"
            ],
            "activeShare": 33.2,
            "activeInterval": 1.7
          },
          {
            "combination": "Left",
            "effect": [
              33.7,
              32.9,
              33.4
            ],
            "interval": [
              11.0,
              1.4,
              10.4
            ],
            "active": [
              "Left"
            ],
            "activeShare": 32.9,
            "activeInterval": 1.4
          },
          {
            "combination": "Right",
            "effect": [
              29.7,
              37.3,
              33.1
            ],
            "interval": [
              7.0,
              6.5,
              2.1
            ],
            "active": [
              "Right"
            ],
            "activeShare": 33.1,
            "activeInterval": 2.1
          }
        ]
      }
    ]
  }
};
