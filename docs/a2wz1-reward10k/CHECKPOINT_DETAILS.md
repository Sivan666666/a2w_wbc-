# 全检查点分组详情

## M2000 noforce seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.2540 | 0.1501 | 0.1159 | 0.1159 | 0.3438 | 0.1656 |
| turn | 0.2680 | 0.2203 | 0.1285 | 0.1285 | 0.3890 | 0.1389 |
| stop | 0.1046 | 0.1115 | 0.1196 | 0.1196 | 0.3846 | 0.1553 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 35668,
      "xy_vector_RMSE_m_s": 0.2540179193019867,
      "yaw_RMSE_rad_s": 0.15014150738716125,
      "raw_ee_position_vector_RMSE_m": 0.11593606323003769,
      "force_offset_ee_position_vector_RMSE_m": 0.11593606323003769,
      "ee_orientation_angle_RMSE_rad": 0.34380248188972473,
      "ee_position_P95_P99_m": [
        0.19897112771868714,
        0.2635441729426387
      ],
      "ee_offset_P95_P99_m": [
        0.19897112771868714,
        0.2635441729426387
      ],
      "ee_orientation_P95_rad": 0.5682909697294235,
      "force_vector_RMSE_N": 0.20607076585292816,
      "zero_base_force_estimation_RMSE_N": 0.18682534992694855,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.16561063137826623,
      "per_wheel_contact_fraction": [
        0.5557642704945609,
        0.543316137714478,
        0.5261298643041382,
        0.49641134910844453
      ],
      "wheel_speed_RMS_rad_s": 5.156491756439209,
      "wheel_action_RMS": 1.959359049797058,
      "unclipped_policy_wheel_action_RMS": 1.959359049797058,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 2.8036335090277e-05,
      "wheel_position_body_mean_m": [
        [
          0.2431434988975525,
          0.17623506486415863,
          -0.34271568059921265
        ],
        [
          0.2101230025291443,
          -0.23169514536857605,
          -0.33689257502555847
        ],
        [
          -0.19302383065223694,
          0.10647369176149368,
          -0.35668468475341797
        ],
        [
          -0.23667290806770325,
          -0.18476127088069916,
          -0.35979264974594116
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0006467954884283242,
          -0.0006405514723155648,
          -0.00047191133722662964,
          -0.0005922737158834939
        ],
        [
          0.005406928047945258,
          0.004847816121764481,
          0.006005918000126258,
          0.00527553198300302
        ]
      ],
      "failures": 1,
      "ended": 25,
      "zero_force_vector_RMSE_N": 0.20607076585292816
    },
    "turn": {
      "rows": 83482,
      "xy_vector_RMSE_m_s": 0.26797306537628174,
      "yaw_RMSE_rad_s": 0.22027340531349182,
      "raw_ee_position_vector_RMSE_m": 0.12847064435482025,
      "force_offset_ee_position_vector_RMSE_m": 0.12847064435482025,
      "ee_orientation_angle_RMSE_rad": 0.3890397250652313,
      "ee_position_P95_P99_m": [
        0.21871349737048149,
        0.31126327663660075
      ],
      "ee_offset_P95_P99_m": [
        0.21871349737048149,
        0.31126327663660075
      ],
      "ee_orientation_P95_rad": 0.580399352312088,
      "force_vector_RMSE_N": 0.24021568894386292,
      "zero_base_force_estimation_RMSE_N": 0.21619927883148193,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.1388682590258978,
      "per_wheel_contact_fraction": [
        0.5311564169521573,
        0.5291919216118445,
        0.5067559473898565,
        0.47316786852255577
      ],
      "wheel_speed_RMS_rad_s": 6.082149028778076,
      "wheel_action_RMS": 2.515366554260254,
      "unclipped_policy_wheel_action_RMS": 2.515366554260254,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.0005779689034761985,
      "wheel_position_body_mean_m": [
        [
          0.24056051671504974,
          0.18898747861385345,
          -0.33777737617492676
        ],
        [
          0.21263732016086578,
          -0.231096550822258,
          -0.3269059658050537
        ],
        [
          -0.18403498828411102,
          0.10881951451301575,
          -0.3495994806289673
        ],
        [
          -0.22827664017677307,
          -0.192490354180336,
          -0.34942296147346497
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.000890551513293758,
          -0.000805496582761407,
          -0.000794323971495032,
          -0.0007772594131529335
        ],
        [
          0.005453175101429223,
          0.0047029042486101385,
          0.00568825081270188,
          0.005225486392155288
        ]
      ],
      "failures": 6,
      "ended": 68,
      "zero_force_vector_RMSE_N": 0.24021568894386292
    },
    "stop": {
      "rows": 56850,
      "xy_vector_RMSE_m_s": 0.1046028882265091,
      "yaw_RMSE_rad_s": 0.11145979166030884,
      "raw_ee_position_vector_RMSE_m": 0.11962936073541641,
      "force_offset_ee_position_vector_RMSE_m": 0.11962936073541641,
      "ee_orientation_angle_RMSE_rad": 0.38462498784065247,
      "ee_position_P95_P99_m": [
        0.19453951269388195,
        0.3203210100531583
      ],
      "ee_offset_P95_P99_m": [
        0.19453951269388195,
        0.3203210100531583
      ],
      "ee_orientation_P95_rad": 0.5376586705446242,
      "force_vector_RMSE_N": 0.15815205872058868,
      "zero_base_force_estimation_RMSE_N": 0.14230524003505707,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.15530343007915567,
      "per_wheel_contact_fraction": [
        0.5489006156552331,
        0.5598592788038699,
        0.5194019349164468,
        0.5037818821459983
      ],
      "wheel_speed_RMS_rad_s": 2.0010812282562256,
      "wheel_action_RMS": 1.1082497835159302,
      "unclipped_policy_wheel_action_RMS": 1.1082497835159302,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 3.5180299032541776e-05,
      "wheel_position_body_mean_m": [
        [
          0.2374112457036972,
          0.18321937322616577,
          -0.35270294547080994
        ],
        [
          0.22446031868457794,
          -0.2299361228942871,
          -0.3351376950740814
        ],
        [
          -0.222915917634964,
          0.10102502256631851,
          -0.36341530084609985
        ],
        [
          -0.23475241661071777,
          -0.1878049522638321,
          -0.3571266531944275
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0013298764801584185,
          -0.00148132455535233,
          -0.0015664565097540618,
          -0.0016025265213102102
        ],
        [
          0.004375078632496295,
          0.0036292900927364815,
          0.004314558030106124,
          0.0037779927952215028
        ]
      ],
      "failures": 1,
      "ended": 41,
      "zero_force_vector_RMSE_N": 0.15815205872058868
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.1781245470046997,
    "body_xy_velocity_change_RMS_m_s2": 1.1936843395233154,
    "wheel_speed_delta_RMS_rad_s": 1.4386721849441528,
    "action_delta_RMS": 0.1934233158826828
  },
  "wheel_position_body_mean_m": [
    [
      0.24006633460521698,
      0.18453992903232574,
      -0.3435976505279541
    ],
    [
      0.2159479558467865,
      -0.2308371365070343,
      -0.33158665895462036
    ],
    [
      -0.19841523468494415,
      0.10582747310400009,
      -0.35549819469451904
    ],
    [
      -0.23207013309001923,
      -0.18941298127174377,
      -0.3540134131908417
    ]
  ],
  "leg_velocity_rms": 0.5727319121360779,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 0.3079936749191664
}
```

## M2000 force seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.3215 | 0.2219 | 0.2715 | 0.2523 | 0.5186 | 0.1309 |
| turn | 0.3488 | 0.2966 | 0.2617 | 0.2530 | 0.5539 | 0.1433 |
| stop | 0.2406 | 0.1872 | 0.2431 | 0.2412 | 0.4845 | 0.1290 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 39357,
      "xy_vector_RMSE_m_s": 0.3215087950229645,
      "yaw_RMSE_rad_s": 0.221931591629982,
      "raw_ee_position_vector_RMSE_m": 0.27151456475257874,
      "force_offset_ee_position_vector_RMSE_m": 0.25227412581443787,
      "ee_orientation_angle_RMSE_rad": 0.5185643434524536,
      "ee_position_P95_P99_m": [
        0.5600132822990416,
        0.9706650662422186
      ],
      "ee_offset_P95_P99_m": [
        0.4590689182281493,
        0.7298159170150763
      ],
      "ee_orientation_P95_rad": 0.942916202545166,
      "force_vector_RMSE_N": 33.12675094604492,
      "zero_base_force_estimation_RMSE_N": 0.3545282185077667,
      "nonzero_force_rows": 31792,
      "nonzero_force_vector_RMSE_N": 36.857791900634766,
      "four_wheel_contact_fraction": 0.13092969484462738,
      "per_wheel_contact_fraction": [
        0.5595192723022588,
        0.48624132936961656,
        0.4920344538455675,
        0.46830297024671597
      ],
      "wheel_speed_RMS_rad_s": 6.071072101593018,
      "wheel_action_RMS": 2.099716901779175,
      "unclipped_policy_wheel_action_RMS": 2.099716901779175,
      "wheel_target_clipped_any_fraction": 0.0003303097288919379,
      "wheel_torque_saturation_axis_fraction": 0.0010036334070178113,
      "wheel_position_body_mean_m": [
        [
          0.24285101890563965,
          0.17296668887138367,
          -0.3517145812511444
        ],
        [
          0.21614892780780792,
          -0.22134456038475037,
          -0.3431016504764557
        ],
        [
          -0.21345487236976624,
          0.11556904017925262,
          -0.3675638437271118
        ],
        [
          -0.24090254306793213,
          -0.19092519581317902,
          -0.36758121848106384
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0004425274673849344,
          -0.00043211469426751147,
          -0.00016459040343761583,
          -0.0004537101089954372
        ],
        [
          0.006637231748551116,
          0.0061627224050462195,
          0.007946750894188878,
          0.008203983526676837
        ]
      ],
      "failures": 37,
      "ended": 55,
      "zero_force_vector_RMSE_N": 0.2017732560634613
    },
    "turn": {
      "rows": 81880,
      "xy_vector_RMSE_m_s": 0.3487560451030731,
      "yaw_RMSE_rad_s": 0.296576589345932,
      "raw_ee_position_vector_RMSE_m": 0.2616819143295288,
      "force_offset_ee_position_vector_RMSE_m": 0.2530074715614319,
      "ee_orientation_angle_RMSE_rad": 0.5539072751998901,
      "ee_position_P95_P99_m": [
        0.5293449342250826,
        0.8898490536212931
      ],
      "ee_offset_P95_P99_m": [
        0.4656685411930085,
        0.694055498838427
      ],
      "ee_orientation_P95_rad": 0.9670594632625581,
      "force_vector_RMSE_N": 32.45964050292969,
      "zero_base_force_estimation_RMSE_N": 0.3378375768661499,
      "nonzero_force_rows": 61470,
      "nonzero_force_vector_RMSE_N": 37.46258544921875,
      "four_wheel_contact_fraction": 0.1432828529555447,
      "per_wheel_contact_fraction": [
        0.5638006839276991,
        0.5001221299462628,
        0.49627503663898387,
        0.4649364924279433
      ],
      "wheel_speed_RMS_rad_s": 7.341475009918213,
      "wheel_action_RMS": 2.635965347290039,
      "unclipped_policy_wheel_action_RMS": 2.635965347290039,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.0015052515876893015,
      "wheel_position_body_mean_m": [
        [
          0.23901979625225067,
          0.1763973981142044,
          -0.3457338511943817
        ],
        [
          0.21340404450893402,
          -0.22522908449172974,
          -0.3412263095378876
        ],
        [
          -0.2081989049911499,
          0.11447980254888535,
          -0.3563525378704071
        ],
        [
          -0.2390478104352951,
          -0.20027808845043182,
          -0.35928305983543396
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0005962456855922939,
          -0.00044278789311647405,
          -0.00044833612628281116,
          -0.0003734295070171355
        ],
        [
          0.007323057996109128,
          0.006152423890307545,
          0.007594392438419168,
          0.009980069771409064
        ]
      ],
      "failures": 87,
      "ended": 133,
      "zero_force_vector_RMSE_N": 0.2529425621032715
    },
    "stop": {
      "rows": 54763,
      "xy_vector_RMSE_m_s": 0.24059359729290009,
      "yaw_RMSE_rad_s": 0.18718977272510529,
      "raw_ee_position_vector_RMSE_m": 0.24311664700508118,
      "force_offset_ee_position_vector_RMSE_m": 0.24122299253940582,
      "ee_orientation_angle_RMSE_rad": 0.48447903990745544,
      "ee_position_P95_P99_m": [
        0.49840039908885897,
        0.8683780276775339
      ],
      "ee_offset_P95_P99_m": [
        0.45215728580951686,
        0.6457851088047027
      ],
      "ee_orientation_P95_rad": 0.854769998788833,
      "force_vector_RMSE_N": 32.13039016723633,
      "zero_base_force_estimation_RMSE_N": 0.3353974223136902,
      "nonzero_force_rows": 41822,
      "nonzero_force_vector_RMSE_N": 36.76679992675781,
      "four_wheel_contact_fraction": 0.12899220276464035,
      "per_wheel_contact_fraction": [
        0.570001643445392,
        0.5085550462903785,
        0.49005715537863154,
        0.47303836531965016
      ],
      "wheel_speed_RMS_rad_s": 3.48280930519104,
      "wheel_action_RMS": 1.33745539188385,
      "unclipped_policy_wheel_action_RMS": 1.33745539188385,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.0003241239523035626,
      "wheel_position_body_mean_m": [
        [
          0.24214835464954376,
          0.17487835884094238,
          -0.3657188415527344
        ],
        [
          0.22331564128398895,
          -0.2186848223209381,
          -0.35380232334136963
        ],
        [
          -0.23979638516902924,
          0.10770274698734283,
          -0.37609899044036865
        ],
        [
          -0.2439546436071396,
          -0.19550678133964539,
          -0.3715807795524597
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.001489001549780369,
          -0.00142543843947351,
          -0.0011405323073267939,
          -0.0015041014412418008
        ],
        [
          0.005980906402692187,
          0.004558142716065045,
          0.006618705879896871,
          0.005383374052122232
        ]
      ],
      "failures": 43,
      "ended": 73,
      "zero_force_vector_RMSE_N": 0.16752482950687408
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.3450047969818115,
    "body_xy_velocity_change_RMS_m_s2": 1.5037293434143066,
    "wheel_speed_delta_RMS_rad_s": 1.5908210277557373,
    "action_delta_RMS": 0.20105302333831787
  },
  "wheel_position_body_mean_m": [
    [
      0.24084821343421936,
      0.1751570999622345,
      -0.3532871901988983
    ],
    [
      0.21710073947906494,
      -0.22232408821582794,
      -0.3455558121204376
    ],
    [
      -0.2192065417766571,
      0.11261507123708725,
      -0.36500656604766846
    ],
    [
      -0.2409881055355072,
      -0.19670172035694122,
      -0.36496806144714355
    ]
  ],
  "leg_velocity_rms": 0.703029990196228,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 2.3880186023742507
}
```

## M4000 noforce seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.2098 | 0.1280 | 0.0737 | 0.0737 | 0.3486 | 0.1880 |
| turn | 0.2216 | 0.1662 | 0.0802 | 0.0802 | 0.3396 | 0.1511 |
| stop | 0.0886 | 0.0903 | 0.0703 | 0.0703 | 0.3273 | 0.1491 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 38515,
      "xy_vector_RMSE_m_s": 0.20977503061294556,
      "yaw_RMSE_rad_s": 0.1280428171157837,
      "raw_ee_position_vector_RMSE_m": 0.07372621446847916,
      "force_offset_ee_position_vector_RMSE_m": 0.07372621446847916,
      "ee_orientation_angle_RMSE_rad": 0.3485569953918457,
      "ee_position_P95_P99_m": [
        0.13553173393011092,
        0.17523202031850815
      ],
      "ee_offset_P95_P99_m": [
        0.13553173393011092,
        0.17523202031850815
      ],
      "ee_orientation_P95_rad": 0.5652117431163788,
      "force_vector_RMSE_N": 0.06931483745574951,
      "zero_base_force_estimation_RMSE_N": 0.07252182811498642,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.18795274568349993,
      "per_wheel_contact_fraction": [
        0.5971699337920291,
        0.5666883032584707,
        0.5298974425548487,
        0.5038816045696481
      ],
      "wheel_speed_RMS_rad_s": 5.700347423553467,
      "wheel_action_RMS": 1.9279088973999023,
      "unclipped_policy_wheel_action_RMS": 1.9279088973999023,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.00020122030377774894,
      "wheel_position_body_mean_m": [
        [
          0.23080866038799286,
          0.12896303832530975,
          -0.36932021379470825
        ],
        [
          0.1945919245481491,
          -0.16071882843971252,
          -0.36656999588012695
        ],
        [
          -0.2292604148387909,
          0.16811832785606384,
          -0.3920195698738098
        ],
        [
          -0.26769137382507324,
          -0.1639644056558609,
          -0.3878515660762787
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0003777129948139193,
          -0.000549563963431865,
          -0.00019208095967769567,
          -0.000441129431128502
        ],
        [
          0.005732419356703748,
          0.00490682000666856,
          0.007161939470097421,
          0.005164585867896675
        ]
      ],
      "failures": 0,
      "ended": 26,
      "zero_force_vector_RMSE_N": 0.06931483745574951
    },
    "turn": {
      "rows": 81735,
      "xy_vector_RMSE_m_s": 0.22163675725460052,
      "yaw_RMSE_rad_s": 0.16621088981628418,
      "raw_ee_position_vector_RMSE_m": 0.08018414676189423,
      "force_offset_ee_position_vector_RMSE_m": 0.08018414676189423,
      "ee_orientation_angle_RMSE_rad": 0.33962491154670715,
      "ee_position_P95_P99_m": [
        0.13790587186813355,
        0.19412092655897153
      ],
      "ee_offset_P95_P99_m": [
        0.13790587186813355,
        0.19412092655897153
      ],
      "ee_orientation_P95_rad": 0.5515643298625946,
      "force_vector_RMSE_N": 0.07917509227991104,
      "zero_base_force_estimation_RMSE_N": 0.08511365950107574,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.15107359148467608,
      "per_wheel_contact_fraction": [
        0.5769009604208724,
        0.5577537162782162,
        0.5014131033217104,
        0.4761974674252156
      ],
      "wheel_speed_RMS_rad_s": 6.551973819732666,
      "wheel_action_RMS": 2.419203042984009,
      "unclipped_policy_wheel_action_RMS": 2.419203042984009,
      "wheel_target_clipped_any_fraction": 0.00044044778858506146,
      "wheel_torque_saturation_axis_fraction": 0.000700434330458188,
      "wheel_position_body_mean_m": [
        [
          0.22422446310520172,
          0.14642958343029022,
          -0.36429062485694885
        ],
        [
          0.18315285444259644,
          -0.15881812572479248,
          -0.36159637570381165
        ],
        [
          -0.20542411506175995,
          0.1817430853843689,
          -0.3901172876358032
        ],
        [
          -0.24490588903427124,
          -0.15887080132961273,
          -0.38400328159332275
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0004919750988483431,
          -0.0006884888862259686,
          -0.00013794533151667565,
          -0.0004770115390419962
        ],
        [
          0.005670421350747347,
          0.004713558185845615,
          0.006808309908956292,
          0.005422247149050238
        ]
      ],
      "failures": 1,
      "ended": 57,
      "zero_force_vector_RMSE_N": 0.07917509227991104
    },
    "stop": {
      "rows": 55750,
      "xy_vector_RMSE_m_s": 0.08861660212278366,
      "yaw_RMSE_rad_s": 0.09029925614595413,
      "raw_ee_position_vector_RMSE_m": 0.07032043486833572,
      "force_offset_ee_position_vector_RMSE_m": 0.07032043486833572,
      "ee_orientation_angle_RMSE_rad": 0.3272925615310669,
      "ee_position_P95_P99_m": [
        0.12396793663501733,
        0.1723244546353818
      ],
      "ee_offset_P95_P99_m": [
        0.12396793663501733,
        0.1723244546353818
      ],
      "ee_orientation_P95_rad": 0.5295754402875898,
      "force_vector_RMSE_N": 0.04561300948262215,
      "zero_base_force_estimation_RMSE_N": 0.04762665927410126,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.14907623318385652,
      "per_wheel_contact_fraction": [
        0.5725560538116592,
        0.568914798206278,
        0.5361076233183857,
        0.4970224215246637
      ],
      "wheel_speed_RMS_rad_s": 1.8077443838119507,
      "wheel_action_RMS": 0.9721143245697021,
      "unclipped_policy_wheel_action_RMS": 0.9721143245697021,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 1.7937219730941705e-05,
      "wheel_position_body_mean_m": [
        [
          0.24248047173023224,
          0.1415807157754898,
          -0.38411596417427063
        ],
        [
          0.207136332988739,
          -0.16881248354911804,
          -0.3731389045715332
        ],
        [
          -0.25570905208587646,
          0.16633068025112152,
          -0.4056386351585388
        ],
        [
          -0.2832159698009491,
          -0.15463855862617493,
          -0.3934740722179413
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.002454901752062142,
          -0.0024102558381855488,
          -0.0020482423715293407,
          -0.0024128133011981846
        ],
        [
          0.0037318515670485787,
          0.0034365456483792427,
          0.004180188753874972,
          0.0038059285122435515
        ]
      ],
      "failures": 0,
      "ended": 46,
      "zero_force_vector_RMSE_N": 0.04561300948262215
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.1181790828704834,
    "body_xy_velocity_change_RMS_m_s2": 1.126086950302124,
    "wheel_speed_delta_RMS_rad_s": 1.7322134971618652,
    "action_delta_RMS": 0.2261420041322708
  },
  "wheel_position_body_mean_m": [
    [
      0.23145030438899994,
      0.14107219874858856,
      -0.37166979908943176
    ],
    [
      0.19325299561023712,
      -0.16240082681179047,
      -0.36633914709091187
    ],
    [
      -0.2265693098306656,
      0.1738818734884262,
      -0.3954536020755768
    ],
    [
      -0.2620275318622589,
      -0.15864378213882446,
      -0.3878425061702728
    ]
  ],
  "leg_velocity_rms": 0.6283658742904663,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 0.398841341592065
}
```

## M4000 force seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.3190 | 0.2987 | 0.1853 | 0.2198 | 0.3960 | 0.1376 |
| turn | 0.3344 | 0.3024 | 0.1971 | 0.2216 | 0.3588 | 0.0968 |
| stop | 0.2639 | 0.2743 | 0.2125 | 0.2322 | 0.3903 | 0.1910 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 41485,
      "xy_vector_RMSE_m_s": 0.31904736161231995,
      "yaw_RMSE_rad_s": 0.2987460494041443,
      "raw_ee_position_vector_RMSE_m": 0.18529465794563293,
      "force_offset_ee_position_vector_RMSE_m": 0.21981710195541382,
      "ee_orientation_angle_RMSE_rad": 0.39597609639167786,
      "ee_position_P95_P99_m": [
        0.35654922127723687,
        0.7756286048889157
      ],
      "ee_offset_P95_P99_m": [
        0.4110861718654629,
        0.5983766293525666
      ],
      "ee_orientation_P95_rad": 0.687110900878906,
      "force_vector_RMSE_N": 32.263084411621094,
      "zero_base_force_estimation_RMSE_N": 0.13968047499656677,
      "nonzero_force_rows": 31253,
      "nonzero_force_vector_RMSE_N": 37.17109680175781,
      "four_wheel_contact_fraction": 0.13761600578522357,
      "per_wheel_contact_fraction": [
        0.5400988309027359,
        0.5279016511992286,
        0.4736169699891527,
        0.45669519103290346
      ],
      "wheel_speed_RMS_rad_s": 7.114875316619873,
      "wheel_action_RMS": 2.3774185180664062,
      "unclipped_policy_wheel_action_RMS": 2.3774185180664062,
      "wheel_target_clipped_any_fraction": 0.0031336627696757864,
      "wheel_torque_saturation_axis_fraction": 0.0031396890442328554,
      "wheel_position_body_mean_m": [
        [
          0.2267463207244873,
          0.1321379691362381,
          -0.3720182180404663
        ],
        [
          0.194353386759758,
          -0.15653935074806213,
          -0.3720593750476837
        ],
        [
          -0.2341219186782837,
          0.16922815144062042,
          -0.3946615755558014
        ],
        [
          -0.2673160433769226,
          -0.16501380503177643,
          -0.3896021246910095
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.00035474482923746053,
          -0.000721017122268677,
          -8.724511280888692e-05,
          -0.00040525779128074667
        ],
        [
          0.007914164945483191,
          0.005807959288358685,
          0.014588681980967508,
          0.007501179262995711
        ]
      ],
      "failures": 33,
      "ended": 53,
      "zero_force_vector_RMSE_N": 0.0682055875658989
    },
    "turn": {
      "rows": 75910,
      "xy_vector_RMSE_m_s": 0.33443450927734375,
      "yaw_RMSE_rad_s": 0.3024333417415619,
      "raw_ee_position_vector_RMSE_m": 0.1971220225095749,
      "force_offset_ee_position_vector_RMSE_m": 0.22155307233333588,
      "ee_orientation_angle_RMSE_rad": 0.3587818145751953,
      "ee_position_P95_P99_m": [
        0.3783310353755951,
        0.8593905299901975
      ],
      "ee_offset_P95_P99_m": [
        0.42379104942083373,
        0.6600155168771792
      ],
      "ee_orientation_P95_rad": 0.6418839573860172,
      "force_vector_RMSE_N": 32.086997985839844,
      "zero_base_force_estimation_RMSE_N": 0.22626036405563354,
      "nonzero_force_rows": 56375,
      "nonzero_force_vector_RMSE_N": 37.23359298706055,
      "four_wheel_contact_fraction": 0.09677249374258991,
      "per_wheel_contact_fraction": [
        0.5247793439599526,
        0.49739164800421554,
        0.44958503490976154,
        0.42026083519957846
      ],
      "wheel_speed_RMS_rad_s": 8.13252067565918,
      "wheel_action_RMS": 2.7467548847198486,
      "unclipped_policy_wheel_action_RMS": 2.7467548847198486,
      "wheel_target_clipped_any_fraction": 0.0027796074298511394,
      "wheel_torque_saturation_axis_fraction": 0.0026083519957844814,
      "wheel_position_body_mean_m": [
        [
          0.22368067502975464,
          0.14554379880428314,
          -0.3758137822151184
        ],
        [
          0.18530172109603882,
          -0.15876898169517517,
          -0.37144535779953003
        ],
        [
          -0.2217131108045578,
          0.18390482664108276,
          -0.39752069115638733
        ],
        [
          -0.2495807707309723,
          -0.15872345864772797,
          -0.38652756810188293
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0008245467767119402,
          -0.0010736297070980073,
          -0.0005524425581097604,
          -0.0007013896980788553
        ],
        [
          0.008113035513088108,
          0.00723618026124314,
          0.014759045684564652,
          0.016775013418868206
        ]
      ],
      "failures": 71,
      "ended": 107,
      "zero_force_vector_RMSE_N": 0.07979254424571991
    },
    "stop": {
      "rows": 58605,
      "xy_vector_RMSE_m_s": 0.26386451721191406,
      "yaw_RMSE_rad_s": 0.2743305563926697,
      "raw_ee_position_vector_RMSE_m": 0.212535560131073,
      "force_offset_ee_position_vector_RMSE_m": 0.23215830326080322,
      "ee_orientation_angle_RMSE_rad": 0.39027339220046997,
      "ee_position_P95_P99_m": [
        0.4045374870300292,
        0.941633758544921
      ],
      "ee_offset_P95_P99_m": [
        0.41940450072288515,
        0.7497165966033935
      ],
      "ee_orientation_P95_rad": 0.6843122482299795,
      "force_vector_RMSE_N": 34.21373748779297,
      "zero_base_force_estimation_RMSE_N": 0.17092569172382355,
      "nonzero_force_rows": 45335,
      "nonzero_force_vector_RMSE_N": 38.900123596191406,
      "four_wheel_contact_fraction": 0.19099052981827488,
      "per_wheel_contact_fraction": [
        0.5911441003327361,
        0.5575633478372153,
        0.532906748570941,
        0.49302960498251003
      ],
      "wheel_speed_RMS_rad_s": 4.791390419006348,
      "wheel_action_RMS": 1.926037311553955,
      "unclipped_policy_wheel_action_RMS": 1.9260369539260864,
      "wheel_target_clipped_any_fraction": 0.004760685948297927,
      "wheel_torque_saturation_axis_fraction": 0.0044023547478884055,
      "wheel_position_body_mean_m": [
        [
          0.24257493019104004,
          0.14111635088920593,
          -0.3906470239162445
        ],
        [
          0.20675282180309296,
          -0.1599959433078766,
          -0.3818121552467346
        ],
        [
          -0.2608337104320526,
          0.1671215146780014,
          -0.40807801485061646
        ],
        [
          -0.2806609869003296,
          -0.16360031068325043,
          -0.39420950412750244
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0008655347675085067,
          -0.001225451584905386,
          -0.0008466840907931329,
          -0.0010041728429496287
        ],
        [
          0.007408862099051469,
          0.005835006117820734,
          0.007621714085340476,
          0.006152366839349263
        ]
      ],
      "failures": 70,
      "ended": 97,
      "zero_force_vector_RMSE_N": 0.05138055980205536
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.4810072183609009,
    "body_xy_velocity_change_RMS_m_s2": 1.844445824623108,
    "wheel_speed_delta_RMS_rad_s": 2.006277561187744,
    "action_delta_RMS": 0.2415490597486496
  },
  "wheel_position_body_mean_m": [
    [
      0.23069657385349274,
      0.14090897142887115,
      -0.3798610270023346
    ],
    [
      0.1945795863866806,
      -0.15865154564380646,
      -0.37504613399505615
    ],
    [
      -0.2376643270254135,
      0.1748569905757904,
      -0.4003637731075287
    ],
    [
      -0.2641129791736603,
      -0.1618298590183258,
      -0.3898146450519562
    ]
  ],
  "leg_velocity_rms": 0.8290520906448364,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 3.252775604030128
}
```

## M6000 noforce seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.1763 | 0.1418 | 0.0833 | 0.0833 | 0.2613 | 0.1378 |
| turn | 0.1699 | 0.1820 | 0.0867 | 0.0867 | 0.2684 | 0.0995 |
| stop | 0.0928 | 0.0961 | 0.0876 | 0.0876 | 0.3019 | 0.1340 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 39494,
      "xy_vector_RMSE_m_s": 0.17626577615737915,
      "yaw_RMSE_rad_s": 0.14182791113853455,
      "raw_ee_position_vector_RMSE_m": 0.083336241543293,
      "force_offset_ee_position_vector_RMSE_m": 0.083336241543293,
      "ee_orientation_angle_RMSE_rad": 0.2612532377243042,
      "ee_position_P95_P99_m": [
        0.1370673432946205,
        0.1831672973930835
      ],
      "ee_offset_P95_P99_m": [
        0.1370673432946205,
        0.1831672973930835
      ],
      "ee_orientation_P95_rad": 0.4233678951859474,
      "force_vector_RMSE_N": 0.0156767088919878,
      "zero_base_force_estimation_RMSE_N": 0.024243894964456558,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.13784372309717932,
      "per_wheel_contact_fraction": [
        0.510381323745379,
        0.5333721577961209,
        0.4902516838000709,
        0.47873094647288195
      ],
      "wheel_speed_RMS_rad_s": 6.420337200164795,
      "wheel_action_RMS": 2.007418632507324,
      "unclipped_policy_wheel_action_RMS": 2.007418632507324,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.00015192181090798603,
      "wheel_position_body_mean_m": [
        [
          0.26075711846351624,
          0.09618794173002243,
          -0.40759143233299255
        ],
        [
          0.2737710773944855,
          -0.15138620138168335,
          -0.37788015604019165
        ],
        [
          -0.3591502904891968,
          0.11464475095272064,
          -0.43299832940101624
        ],
        [
          -0.2541394829750061,
          -0.20134881138801575,
          -0.3946390450000763
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -9.130441583693038e-05,
          -0.00029674563556909405,
          0.0001506516223889775,
          -0.00013761495240032688
        ],
        [
          0.006826475483365356,
          0.005552575037465431,
          0.008351507131010292,
          0.006405925445258607
        ]
      ],
      "failures": 0,
      "ended": 20,
      "zero_force_vector_RMSE_N": 0.0156767088919878
    },
    "turn": {
      "rows": 80763,
      "xy_vector_RMSE_m_s": 0.16989079117774963,
      "yaw_RMSE_rad_s": 0.18197587132453918,
      "raw_ee_position_vector_RMSE_m": 0.08670524507761002,
      "force_offset_ee_position_vector_RMSE_m": 0.08670524507761002,
      "ee_orientation_angle_RMSE_rad": 0.2683524191379547,
      "ee_position_P95_P99_m": [
        0.14191751480102538,
        0.18802400797605515
      ],
      "ee_offset_P95_P99_m": [
        0.14191751480102538,
        0.18802400797605515
      ],
      "ee_orientation_P95_rad": 0.43324425220489454,
      "force_vector_RMSE_N": 0.016353709623217583,
      "zero_base_force_estimation_RMSE_N": 0.025370076298713684,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.0995381548481359,
      "per_wheel_contact_fraction": [
        0.4898158810346322,
        0.5141958570137315,
        0.4502061587608187,
        0.45384643958248205
      ],
      "wheel_speed_RMS_rad_s": 7.11103630065918,
      "wheel_action_RMS": 2.3107616901397705,
      "unclipped_policy_wheel_action_RMS": 2.3107616901397705,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.0002847838738035982,
      "wheel_position_body_mean_m": [
        [
          0.269804984331131,
          0.10860254615545273,
          -0.40175339579582214
        ],
        [
          0.27253103256225586,
          -0.14856529235839844,
          -0.3751200735569
        ],
        [
          -0.35002851486206055,
          0.12623971700668335,
          -0.4306439459323883
        ],
        [
          -0.24939879775047302,
          -0.20642143487930298,
          -0.3953210115432739
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0003309096791781485,
          -0.0006251287460327147,
          -8.382570376852527e-05,
          -0.0005302286148071295
        ],
        [
          0.006929507145658125,
          0.005593888215720651,
          0.010780511517077675,
          0.006354692167136818
        ]
      ],
      "failures": 0,
      "ended": 64,
      "zero_force_vector_RMSE_N": 0.016353709623217583
    },
    "stop": {
      "rows": 55743,
      "xy_vector_RMSE_m_s": 0.09281837195158005,
      "yaw_RMSE_rad_s": 0.09607826918363571,
      "raw_ee_position_vector_RMSE_m": 0.08755869418382645,
      "force_offset_ee_position_vector_RMSE_m": 0.08755869418382645,
      "ee_orientation_angle_RMSE_rad": 0.30193793773651123,
      "ee_position_P95_P99_m": [
        0.14257594943046564,
        0.18135540902614597
      ],
      "ee_offset_P95_P99_m": [
        0.14257594943046564,
        0.18135540902614597
      ],
      "ee_orientation_P95_rad": 0.45686331391334517,
      "force_vector_RMSE_N": 0.010772289708256721,
      "zero_base_force_estimation_RMSE_N": 0.016777148470282555,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.13398991801661195,
      "per_wheel_contact_fraction": [
        0.5201729365122079,
        0.5395296270383725,
        0.5158495237070125,
        0.4957034964031358
      ],
      "wheel_speed_RMS_rad_s": 2.025001287460327,
      "wheel_action_RMS": 1.0269982814788818,
      "unclipped_policy_wheel_action_RMS": 1.0269982814788818,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 8.969736110363633e-06,
      "wheel_position_body_mean_m": [
        [
          0.2839837372303009,
          0.1148853600025177,
          -0.3993529975414276
        ],
        [
          0.29621320962905884,
          -0.14179439842700958,
          -0.3671911060810089
        ],
        [
          -0.423947811126709,
          0.10649768263101578,
          -0.4281482994556427
        ],
        [
          -0.254143089056015,
          -0.20840665698051453,
          -0.38859352469444275
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.001671187002211809,
          -0.0014608154259622098,
          -0.0019548012316226993,
          -0.0019788535963743926
        ],
        [
          0.0044299534237943455,
          0.004084537055343385,
          0.004244640171527861,
          0.003442273753695188
        ]
      ],
      "failures": 0,
      "ended": 44,
      "zero_force_vector_RMSE_N": 0.010772289708256721
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.437354564666748,
    "body_xy_velocity_change_RMS_m_s2": 1.4386438131332397,
    "wheel_speed_delta_RMS_rad_s": 2.075373649597168,
    "action_delta_RMS": 0.2727411985397339
  },
  "wheel_position_body_mean_m": [
    [
      0.2722657024860382,
      0.10780701041221619,
      -0.4023014008998871
    ],
    [
      0.2803107798099518,
      -0.14705370366573334,
      -0.37323108315467834
    ],
    [
      -0.3754921853542328,
      0.11738357692956924,
      -0.43038082122802734
    ],
    [
      -0.25196558237075806,
      -0.20591162145137787,
      -0.39303794503211975
    ]
  ],
  "leg_velocity_rms": 0.8574914932250977,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 0.8030495852187027
}
```

## M6000 force seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.3153 | 0.2562 | 0.1771 | 0.2239 | 0.2974 | 0.1001 |
| turn | 0.3029 | 0.2713 | 0.2029 | 0.2423 | 0.3645 | 0.0992 |
| stop | 0.2514 | 0.2276 | 0.1965 | 0.2287 | 0.3383 | 0.1680 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 42954,
      "xy_vector_RMSE_m_s": 0.3153046667575836,
      "yaw_RMSE_rad_s": 0.25623634457588196,
      "raw_ee_position_vector_RMSE_m": 0.1770816445350647,
      "force_offset_ee_position_vector_RMSE_m": 0.22391214966773987,
      "ee_orientation_angle_RMSE_rad": 0.2974192500114441,
      "ee_position_P95_P99_m": [
        0.30960041433572766,
        0.7348648488521584
      ],
      "ee_offset_P95_P99_m": [
        0.4209163561463356,
        0.5753061020374302
      ],
      "ee_orientation_P95_rad": 0.5290356427431105,
      "force_vector_RMSE_N": 32.20964813232422,
      "zero_base_force_estimation_RMSE_N": 0.03360052406787872,
      "nonzero_force_rows": 32946,
      "nonzero_force_vector_RMSE_N": 36.77785873413086,
      "four_wheel_contact_fraction": 0.10008381058807096,
      "per_wheel_contact_fraction": [
        0.5221865251198957,
        0.498603156865484,
        0.44459188899753227,
        0.43441821483447407
      ],
      "wheel_speed_RMS_rad_s": 7.512270927429199,
      "wheel_action_RMS": 2.253263235092163,
      "unclipped_policy_wheel_action_RMS": 2.253262996673584,
      "wheel_target_clipped_any_fraction": 0.0006285794105321972,
      "wheel_torque_saturation_axis_fraction": 0.001140755226521395,
      "wheel_position_body_mean_m": [
        [
          0.25950318574905396,
          0.09894225001335144,
          -0.40492212772369385
        ],
        [
          0.2734067142009735,
          -0.1508810967206955,
          -0.3787441551685333
        ],
        [
          -0.34878310561180115,
          0.1147380918264389,
          -0.42891573905944824
        ],
        [
          -0.25402748584747314,
          -0.1978539675474167,
          -0.3963371515274048
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.00029535111156292265,
          -0.0005800540093332529,
          0.00033976500446442504,
          -0.00032017050893045967
        ],
        [
          0.008879934065043917,
          0.008118188332766296,
          0.02266454519331452,
          0.012519170317798825
        ]
      ],
      "failures": 14,
      "ended": 35,
      "zero_force_vector_RMSE_N": 0.015515206381678581
    },
    "turn": {
      "rows": 81843,
      "xy_vector_RMSE_m_s": 0.30285581946372986,
      "yaw_RMSE_rad_s": 0.2713145911693573,
      "raw_ee_position_vector_RMSE_m": 0.20292697846889496,
      "force_offset_ee_position_vector_RMSE_m": 0.24233731627464294,
      "ee_orientation_angle_RMSE_rad": 0.3644942045211792,
      "ee_position_P95_P99_m": [
        0.3907507061958311,
        0.8344329452514649
      ],
      "ee_offset_P95_P99_m": [
        0.44628898501396175,
        0.6549131214618691
      ],
      "ee_orientation_P95_rad": 0.6488417029380793,
      "force_vector_RMSE_N": 33.703975677490234,
      "zero_base_force_estimation_RMSE_N": 0.03394975885748863,
      "nonzero_force_rows": 62018,
      "nonzero_force_vector_RMSE_N": 38.71800994873047,
      "four_wheel_contact_fraction": 0.09923878645699694,
      "per_wheel_contact_fraction": [
        0.5137885952372225,
        0.49252837750326844,
        0.43836369634544187,
        0.43356181958139367
      ],
      "wheel_speed_RMS_rad_s": 8.004837036132812,
      "wheel_action_RMS": 2.473811388015747,
      "unclipped_policy_wheel_action_RMS": 2.473811388015747,
      "wheel_target_clipped_any_fraction": 0.00032989993035445914,
      "wheel_torque_saturation_axis_fraction": 0.001130212724362499,
      "wheel_position_body_mean_m": [
        [
          0.27164551615715027,
          0.10995493829250336,
          -0.40416067838668823
        ],
        [
          0.2688557505607605,
          -0.15167874097824097,
          -0.37781351804733276
        ],
        [
          -0.32798513770103455,
          0.12448597699403763,
          -0.4324745237827301
        ],
        [
          -0.2515164315700531,
          -0.20052041113376617,
          -0.3989611566066742
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.00011568807065486918,
          -0.00029647594317793857,
          0.0004212546721100805,
          -0.00014220980927348147
        ],
        [
          0.009107859628042177,
          0.010039158631116147,
          0.023941874381154776,
          0.013932445764541617
        ]
      ],
      "failures": 25,
      "ended": 84,
      "zero_force_vector_RMSE_N": 0.016520479694008827
    },
    "stop": {
      "rows": 51203,
      "xy_vector_RMSE_m_s": 0.25135406851768494,
      "yaw_RMSE_rad_s": 0.22763408720493317,
      "raw_ee_position_vector_RMSE_m": 0.19651751220226288,
      "force_offset_ee_position_vector_RMSE_m": 0.22868582606315613,
      "ee_orientation_angle_RMSE_rad": 0.3383142352104187,
      "ee_position_P95_P99_m": [
        0.40004378855228373,
        0.8236835002899169
      ],
      "ee_offset_P95_P99_m": [
        0.4243431508541102,
        0.6507823097705796
      ],
      "ee_orientation_P95_rad": 0.6321861207485197,
      "force_vector_RMSE_N": 31.65093231201172,
      "zero_base_force_estimation_RMSE_N": 0.028394605964422226,
      "nonzero_force_rows": 38345,
      "nonzero_force_vector_RMSE_N": 36.57461929321289,
      "four_wheel_contact_fraction": 0.16803702908032733,
      "per_wheel_contact_fraction": [
        0.5735601429603734,
        0.5484834872956663,
        0.5122356111946565,
        0.4862605706696873
      ],
      "wheel_speed_RMS_rad_s": 4.283900737762451,
      "wheel_action_RMS": 1.4871689081192017,
      "unclipped_policy_wheel_action_RMS": 1.4871689081192017,
      "wheel_target_clipped_any_fraction": 0.0008202644376306076,
      "wheel_torque_saturation_axis_fraction": 0.0013036345526629299,
      "wheel_position_body_mean_m": [
        [
          0.28216269612312317,
          0.11228781938552856,
          -0.4052216708660126
        ],
        [
          0.2889746427536011,
          -0.13966909050941467,
          -0.3762807846069336
        ],
        [
          -0.39992883801460266,
          0.10988563299179077,
          -0.4309689402580261
        ],
        [
          -0.26120510697364807,
          -0.21172450482845306,
          -0.3925999402999878
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0011743083596229553,
          -0.0012739043496549128,
          -0.001000260356813669,
          -0.0016805037111043931
        ],
        [
          0.007474107749760148,
          0.00553851233981549,
          0.010782525874674214,
          0.0056705303024500485
        ]
      ],
      "failures": 24,
      "ended": 66,
      "zero_force_vector_RMSE_N": 0.010632834397256374
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.731387734413147,
    "body_xy_velocity_change_RMS_m_s2": 1.8552900552749634,
    "wheel_speed_delta_RMS_rad_s": 2.466710090637207,
    "action_delta_RMS": 0.31090325117111206
  },
  "wheel_position_body_mean_m": [
    [
      0.2717421352863312,
      0.10794592648744583,
      -0.4046568274497986
    ],
    [
      0.27581799030303955,
      -0.14798852801322937,
      -0.3775974214076996
    ],
    [
      -0.35399311780929565,
      0.11785872280597687,
      -0.43115976452827454
    ],
    [
      -0.2549487054347992,
      -0.20312818884849548,
      -0.3964724838733673
    ]
  ],
  "leg_velocity_rms": 1.154029130935669,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 3.356552884874549
}
```

## M8000 noforce seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.2371 | 0.1842 | 0.1049 | 0.1049 | 0.3607 | 0.1545 |
| turn | 0.2371 | 0.2977 | 0.1126 | 0.1126 | 0.3817 | 0.1156 |
| stop | 0.1139 | 0.1378 | 0.1095 | 0.1095 | 0.4093 | 0.1259 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 39494,
      "xy_vector_RMSE_m_s": 0.23711563646793365,
      "yaw_RMSE_rad_s": 0.18417012691497803,
      "raw_ee_position_vector_RMSE_m": 0.10494578629732132,
      "force_offset_ee_position_vector_RMSE_m": 0.10494578629732132,
      "ee_orientation_angle_RMSE_rad": 0.36066484451293945,
      "ee_position_P95_P99_m": [
        0.18905209451913832,
        0.24239290684461592
      ],
      "ee_offset_P95_P99_m": [
        0.18905209451913832,
        0.24239290684461592
      ],
      "ee_orientation_P95_rad": 0.5563944131135939,
      "force_vector_RMSE_N": 0.0009134268038906157,
      "zero_base_force_estimation_RMSE_N": 4.7508819989161566e-05,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.15447916139160378,
      "per_wheel_contact_fraction": [
        0.5779358889957968,
        0.5573504836177647,
        0.5090393477490252,
        0.4263179217096268
      ],
      "wheel_speed_RMS_rad_s": 6.7839484214782715,
      "wheel_action_RMS": 2.2358412742614746,
      "unclipped_policy_wheel_action_RMS": 2.2358412742614746,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.0012976654681723806,
      "wheel_position_body_mean_m": [
        [
          0.150191068649292,
          0.10539326071739197,
          -0.3516174852848053
        ],
        [
          0.2341376692056656,
          -0.155790776014328,
          -0.32287049293518066
        ],
        [
          -0.6130566000938416,
          0.029282785952091217,
          -0.31520336866378784
        ],
        [
          -0.29694080352783203,
          -0.15826193988323212,
          -0.28447225689888
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -3.6419379512153682e-06,
          -0.000245403716689907,
          0.0003531230927910655,
          0.0011966457869857549
        ],
        [
          0.007043726717121898,
          0.005284924549050628,
          0.009507222489453838,
          0.14201537677645673
        ]
      ],
      "failures": 0,
      "ended": 20,
      "zero_force_vector_RMSE_N": 0.0009134268038906157
    },
    "turn": {
      "rows": 80763,
      "xy_vector_RMSE_m_s": 0.23709404468536377,
      "yaw_RMSE_rad_s": 0.297671377658844,
      "raw_ee_position_vector_RMSE_m": 0.11263307183980942,
      "force_offset_ee_position_vector_RMSE_m": 0.11263307183980942,
      "ee_orientation_angle_RMSE_rad": 0.3816521167755127,
      "ee_position_P95_P99_m": [
        0.1941126599907875,
        0.2701606738567354
      ],
      "ee_offset_P95_P99_m": [
        0.1941126599907875,
        0.2701606738567354
      ],
      "ee_orientation_P95_rad": 0.611501657962799,
      "force_vector_RMSE_N": 0.0009567465749569237,
      "zero_base_force_estimation_RMSE_N": 4.8906164010986686e-05,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.11558510704159083,
      "per_wheel_contact_fraction": [
        0.5618785830144992,
        0.5244604583782178,
        0.46906380396963954,
        0.4144472097371321
      ],
      "wheel_speed_RMS_rad_s": 7.0718865394592285,
      "wheel_action_RMS": 2.431345224380493,
      "unclipped_policy_wheel_action_RMS": 2.431345224380493,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.0016994168121540803,
      "wheel_position_body_mean_m": [
        [
          0.1551150530576706,
          0.10897945612668991,
          -0.34816405177116394
        ],
        [
          0.24088329076766968,
          -0.15174058079719543,
          -0.322148859500885
        ],
        [
          -0.6032381057739258,
          0.018990201875567436,
          -0.31511959433555603
        ],
        [
          -0.27256321907043457,
          -0.16912201046943665,
          -0.2946988046169281
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0003236946649849415,
          -0.00036438796087168157,
          1.8154866993427832e-05,
          0.0005226106196641921
        ],
        [
          0.00743184788804501,
          0.005617764724418519,
          0.01405189511552453,
          0.10142767959833128
        ]
      ],
      "failures": 0,
      "ended": 64,
      "zero_force_vector_RMSE_N": 0.0009567465749569237
    },
    "stop": {
      "rows": 55743,
      "xy_vector_RMSE_m_s": 0.11389581859111786,
      "yaw_RMSE_rad_s": 0.13779258728027344,
      "raw_ee_position_vector_RMSE_m": 0.1094713807106018,
      "force_offset_ee_position_vector_RMSE_m": 0.1094713807106018,
      "ee_orientation_angle_RMSE_rad": 0.4093021750450134,
      "ee_position_P95_P99_m": [
        0.192397728562355,
        0.2665292721986772
      ],
      "ee_offset_P95_P99_m": [
        0.192397728562355,
        0.2665292721986772
      ],
      "ee_orientation_P95_rad": 0.6070317625999451,
      "force_vector_RMSE_N": 0.0009376692469231784,
      "zero_base_force_estimation_RMSE_N": 3.444981120992452e-05,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.1259171555172847,
      "per_wheel_contact_fraction": [
        0.5838401234235688,
        0.540677753260499,
        0.5092477979297849,
        0.40571910374396786
      ],
      "wheel_speed_RMS_rad_s": 4.137152194976807,
      "wheel_action_RMS": 1.5399643182754517,
      "unclipped_policy_wheel_action_RMS": 1.5399643182754517,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.00018387959026245447,
      "wheel_position_body_mean_m": [
        [
          0.16550450026988983,
          0.11243703216314316,
          -0.33454275131225586
        ],
        [
          0.24623312056064606,
          -0.14041642844676971,
          -0.3062058985233307
        ],
        [
          -0.6409288644790649,
          0.02594594843685627,
          -0.30007168650627136
        ],
        [
          -0.28215157985687256,
          -0.16954801976680756,
          -0.2647172808647156
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0009976517222821711,
          -0.0011465164273977285,
          -0.0011110974103212354,
          -0.00035092426696792245
        ],
        [
          0.005165192591026423,
          0.004572276772931217,
          0.005463599149952635,
          0.16182640248537045
        ]
      ],
      "failures": 0,
      "ended": 44,
      "zero_force_vector_RMSE_N": 0.0009376692469231784
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.5405012369155884,
    "body_xy_velocity_change_RMS_m_s2": 1.5473426580429077,
    "wheel_speed_delta_RMS_rad_s": 1.9350178241729736,
    "action_delta_RMS": 0.27299964427948
  },
  "wheel_position_body_mean_m": [
    [
      0.1573011428117752,
      0.10926958918571472,
      -0.3446246385574341
    ],
    [
      0.2410638928413391,
      -0.14906132221221924,
      -0.3172587752342224
    ],
    [
      -0.6173695921897888,
      0.023503098636865616,
      -0.3103711009025574
    ],
    [
      -0.28107091784477234,
      -0.16681954264640808,
      -0.28290826082229614
    ]
  ],
  "leg_velocity_rms": 0.8361443281173706,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 3.662772200226244
}
```

## M8000 force seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.3578 | 0.3082 | 0.1845 | 0.2283 | 0.3973 | 0.0755 |
| turn | 0.3929 | 0.4031 | 0.2040 | 0.2391 | 0.4512 | 0.0683 |
| stop | 0.3779 | 0.3416 | 0.2019 | 0.2332 | 0.4490 | 0.1040 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 44592,
      "xy_vector_RMSE_m_s": 0.3577585220336914,
      "yaw_RMSE_rad_s": 0.30818361043930054,
      "raw_ee_position_vector_RMSE_m": 0.1844603568315506,
      "force_offset_ee_position_vector_RMSE_m": 0.22832444310188293,
      "ee_orientation_angle_RMSE_rad": 0.3972529470920563,
      "ee_position_P95_P99_m": [
        0.332722197473049,
        0.6696784627437556
      ],
      "ee_offset_P95_P99_m": [
        0.4134373694658279,
        0.5811490064859361
      ],
      "ee_orientation_P95_rad": 0.6850435554981229,
      "force_vector_RMSE_N": 29.55350685119629,
      "zero_base_force_estimation_RMSE_N": 6.685689004370943e-05,
      "nonzero_force_rows": 33697,
      "nonzero_force_vector_RMSE_N": 33.99709701538086,
      "four_wheel_contact_fraction": 0.07546196627197703,
      "per_wheel_contact_fraction": [
        0.4995290635091496,
        0.4730444922856118,
        0.4090644061715106,
        0.3611185862935056
      ],
      "wheel_speed_RMS_rad_s": 7.66559362411499,
      "wheel_action_RMS": 2.4917831420898438,
      "unclipped_policy_wheel_action_RMS": 2.4917831420898438,
      "wheel_target_clipped_any_fraction": 0.003274129888769286,
      "wheel_torque_saturation_axis_fraction": 0.003733853606027987,
      "wheel_position_body_mean_m": [
        [
          0.15198300778865814,
          0.1056002676486969,
          -0.34861135482788086
        ],
        [
          0.23949599266052246,
          -0.15607932209968567,
          -0.3228098750114441
        ],
        [
          -0.6075311303138733,
          0.02983183041214943,
          -0.3152775168418884
        ],
        [
          -0.29375767707824707,
          -0.15473689138889313,
          -0.2895664870738983
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0003627657186007129,
          -0.0005360538512468342,
          0.00022298532479908323,
          0.0009093636739999056
        ],
        [
          0.02042624383792276,
          0.011423816473223247,
          0.043831597737967846,
          0.14375042775273314
        ]
      ],
      "failures": 17,
      "ended": 50,
      "zero_force_vector_RMSE_N": 0.0008889511227607727
    },
    "turn": {
      "rows": 75319,
      "xy_vector_RMSE_m_s": 0.39288341999053955,
      "yaw_RMSE_rad_s": 0.403107613325119,
      "raw_ee_position_vector_RMSE_m": 0.20400169491767883,
      "force_offset_ee_position_vector_RMSE_m": 0.23907196521759033,
      "ee_orientation_angle_RMSE_rad": 0.45124298334121704,
      "ee_position_P95_P99_m": [
        0.37873267829418156,
        0.7896914362907401
      ],
      "ee_offset_P95_P99_m": [
        0.43560516536235805,
        0.6300858020782439
      ],
      "ee_orientation_P95_rad": 0.7580631911754607,
      "force_vector_RMSE_N": 32.32584762573242,
      "zero_base_force_estimation_RMSE_N": 7.116746564861387e-05,
      "nonzero_force_rows": 59371,
      "nonzero_force_vector_RMSE_N": 36.409523010253906,
      "four_wheel_contact_fraction": 0.06832273397150786,
      "per_wheel_contact_fraction": [
        0.4914828927627823,
        0.47074443367543384,
        0.3933270489517917,
        0.37088915147572327
      ],
      "wheel_speed_RMS_rad_s": 8.392077445983887,
      "wheel_action_RMS": 2.712338447570801,
      "unclipped_policy_wheel_action_RMS": 2.712338447570801,
      "wheel_target_clipped_any_fraction": 0.0023500046469018443,
      "wheel_torque_saturation_axis_fraction": 0.004222042246976194,
      "wheel_position_body_mean_m": [
        [
          0.14476746320724487,
          0.11263687163591385,
          -0.350453644990921
        ],
        [
          0.2361971139907837,
          -0.15751461684703827,
          -0.3230295479297638
        ],
        [
          -0.6039965748786926,
          0.0327504426240921,
          -0.3177168369293213
        ],
        [
          -0.3017158806324005,
          -0.15926790237426758,
          -0.28954410552978516
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          0.00011623535305261591,
          -0.0003004886582493784,
          0.00040382672101259287,
          0.0010169891268014906
        ],
        [
          0.027144614033401005,
          0.015325159557163643,
          0.05355297754704933,
          0.1594499051570888
        ]
      ],
      "failures": 24,
      "ended": 74,
      "zero_force_vector_RMSE_N": 0.0008815326145850122
    },
    "stop": {
      "rows": 56089,
      "xy_vector_RMSE_m_s": 0.3778848946094513,
      "yaw_RMSE_rad_s": 0.34162208437919617,
      "raw_ee_position_vector_RMSE_m": 0.2019180953502655,
      "force_offset_ee_position_vector_RMSE_m": 0.23323167860507965,
      "ee_orientation_angle_RMSE_rad": 0.4490303099155426,
      "ee_position_P95_P99_m": [
        0.3866170585155485,
        0.7853355550766006
      ],
      "ee_offset_P95_P99_m": [
        0.4229982316493986,
        0.6495017623901383
      ],
      "ee_orientation_P95_rad": 0.7591225862503052,
      "force_vector_RMSE_N": 33.346065521240234,
      "zero_base_force_estimation_RMSE_N": 5.812416202388704e-05,
      "nonzero_force_rows": 44024,
      "nonzero_force_vector_RMSE_N": 37.63905715942383,
      "four_wheel_contact_fraction": 0.10403109344078161,
      "per_wheel_contact_fraction": [
        0.5201376383961205,
        0.49375100287043805,
        0.4351298828647328,
        0.37989623633867603
      ],
      "wheel_speed_RMS_rad_s": 6.029781341552734,
      "wheel_action_RMS": 2.0024030208587646,
      "unclipped_policy_wheel_action_RMS": 2.0024027824401855,
      "wheel_target_clipped_any_fraction": 0.001854196009912817,
      "wheel_torque_saturation_axis_fraction": 0.0030932981511526325,
      "wheel_position_body_mean_m": [
        [
          0.15053759515285492,
          0.10978907346725464,
          -0.3438717722892761
        ],
        [
          0.2367388904094696,
          -0.1454695463180542,
          -0.3163633942604065
        ],
        [
          -0.6319990158081055,
          0.028202708810567856,
          -0.310712605714798
        ],
        [
          -0.2984965443611145,
          -0.16044674813747406,
          -0.27425047755241394
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.00016826555132865885,
          -0.0004949804767966273,
          -3.438591957092424e-05,
          0.0007018183916807173
        ],
        [
          0.027304956689476915,
          0.016206938266754102,
          0.05973393520712849,
          0.18470430386066436
        ]
      ],
      "failures": 24,
      "ended": 61,
      "zero_force_vector_RMSE_N": 0.000925625441595912
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 2.1231722831726074,
    "body_xy_velocity_change_RMS_m_s2": 2.3623971939086914,
    "wheel_speed_delta_RMS_rad_s": 2.658640146255493,
    "action_delta_RMS": 0.3593732714653015
  },
  "wheel_position_body_mean_m": [
    [
      0.14843438565731049,
      0.1099465861916542,
      -0.3478868305683136
    ],
    [
      0.23720555007457733,
      -0.15331165492534637,
      -0.32084837555885315
    ],
    [
      -0.6138173937797546,
      0.030561499297618866,
      -0.3148667514324188
    ],
    [
      -0.2986716628074646,
      -0.158497154712677,
      -0.2846764028072357
    ]
  ],
  "leg_velocity_rms": 1.3970485925674438,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 8.773166861283272
}
```

## M10000 noforce seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.2884 | 0.1916 | 0.2260 | 0.2260 | 0.4822 | 0.1583 |
| turn | 0.2864 | 0.3930 | 0.2323 | 0.2323 | 0.4981 | 0.1209 |
| stop | 0.0847 | 0.0946 | 0.2266 | 0.2266 | 0.5309 | 0.1177 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 39494,
      "xy_vector_RMSE_m_s": 0.288383811712265,
      "yaw_RMSE_rad_s": 0.19162139296531677,
      "raw_ee_position_vector_RMSE_m": 0.2260277271270752,
      "force_offset_ee_position_vector_RMSE_m": 0.2260277271270752,
      "ee_orientation_angle_RMSE_rad": 0.4821814298629761,
      "ee_position_P95_P99_m": [
        0.40657754242420185,
        0.4888823202252388
      ],
      "ee_offset_P95_P99_m": [
        0.40657754242420185,
        0.4888823202252388
      ],
      "ee_orientation_P95_rad": 0.7820425212383267,
      "force_vector_RMSE_N": 3.7725203037261963,
      "zero_base_force_estimation_RMSE_N": 1.9886008431058144e-06,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.15827720666430345,
      "per_wheel_contact_fraction": [
        0.5394237099306224,
        0.4583481035093938,
        0.4957968298982124,
        0.4715399807565706
      ],
      "wheel_speed_RMS_rad_s": 7.285180568695068,
      "wheel_action_RMS": 4.013307094573975,
      "unclipped_policy_wheel_action_RMS": 4.013307094573975,
      "wheel_target_clipped_any_fraction": 0.00030384362181597207,
      "wheel_torque_saturation_axis_fraction": 0.036246012052463666,
      "wheel_position_body_mean_m": [
        [
          0.7695609927177429,
          0.15325582027435303,
          -0.1226167231798172
        ],
        [
          0.3125687539577484,
          -0.219700425863266,
          -0.13486814498901367
        ],
        [
          -0.21756486594676971,
          0.2105727344751358,
          -0.22049669921398163
        ],
        [
          -0.19133274257183075,
          -0.13745884597301483,
          -0.17108945548534393
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0002144162647891787,
          0.00025805375480558723,
          0.00010932416626019403,
          -0.00038579199463129044
        ],
        [
          0.005706729312427342,
          0.0069164945725351465,
          0.009923740701749902,
          0.005236915638670325
        ]
      ],
      "failures": 0,
      "ended": 20,
      "zero_force_vector_RMSE_N": 3.7725203037261963
    },
    "turn": {
      "rows": 80763,
      "xy_vector_RMSE_m_s": 0.2864167094230652,
      "yaw_RMSE_rad_s": 0.39303091168403625,
      "raw_ee_position_vector_RMSE_m": 0.23225097358226776,
      "force_offset_ee_position_vector_RMSE_m": 0.23225097358226776,
      "ee_orientation_angle_RMSE_rad": 0.4981437921524048,
      "ee_position_P95_P99_m": [
        0.40860184431076024,
        0.5171697425842291
      ],
      "ee_offset_P95_P99_m": [
        0.40860184431076024,
        0.5171697425842291
      ],
      "ee_orientation_P95_rad": 0.8176889181137084,
      "force_vector_RMSE_N": 3.6313631534576416,
      "zero_base_force_estimation_RMSE_N": 2.0386255528137553e-06,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.12089694538340577,
      "per_wheel_contact_fraction": [
        0.5240518554288474,
        0.42305263548902344,
        0.47428896895855777,
        0.4583658358406696
      ],
      "wheel_speed_RMS_rad_s": 7.480472564697266,
      "wheel_action_RMS": 4.13737678527832,
      "unclipped_policy_wheel_action_RMS": 4.13737678527832,
      "wheel_target_clipped_any_fraction": 0.0006810049156173,
      "wheel_torque_saturation_axis_fraction": 0.040145239775639836,
      "wheel_position_body_mean_m": [
        [
          0.7678236365318298,
          0.15108290314674377,
          -0.12616483867168427
        ],
        [
          0.31175661087036133,
          -0.21772998571395874,
          -0.1371212601661682
        ],
        [
          -0.22100014984607697,
          0.2055850625038147,
          -0.2152256816625595
        ],
        [
          -0.19400297105312347,
          -0.1407688558101654,
          -0.16979381442070007
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0004749089665710927,
          -2.6531666662776843e-05,
          6.0013160109520514e-05,
          -0.0007295693457126618
        ],
        [
          0.0056448482684791045,
          0.007928326584398718,
          0.011115494336932886,
          0.005118904726899924
        ]
      ],
      "failures": 0,
      "ended": 64,
      "zero_force_vector_RMSE_N": 3.6313631534576416
    },
    "stop": {
      "rows": 55743,
      "xy_vector_RMSE_m_s": 0.08466464281082153,
      "yaw_RMSE_rad_s": 0.09461709856987,
      "raw_ee_position_vector_RMSE_m": 0.22660931944847107,
      "force_offset_ee_position_vector_RMSE_m": 0.22660931944847107,
      "ee_orientation_angle_RMSE_rad": 0.5308728218078613,
      "ee_position_P95_P99_m": [
        0.39896565377712245,
        0.5407202303409584
      ],
      "ee_offset_P95_P99_m": [
        0.39896565377712245,
        0.5407202303409584
      ],
      "ee_orientation_P95_rad": 0.7649202764034269,
      "force_vector_RMSE_N": 5.469425201416016,
      "zero_base_force_estimation_RMSE_N": 2.0405159375513904e-06,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.1177008772401916,
      "per_wheel_contact_fraction": [
        0.5186122024290045,
        0.44032434565775075,
        0.4952908885420591,
        0.4123925874100784
      ],
      "wheel_speed_RMS_rad_s": 2.921485424041748,
      "wheel_action_RMS": 2.7566208839416504,
      "unclipped_policy_wheel_action_RMS": 2.7566208839416504,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.005789964659239725,
      "wheel_position_body_mean_m": [
        [
          0.7710529565811157,
          0.14984971284866333,
          -0.12359150499105453
        ],
        [
          0.3138541281223297,
          -0.21528160572052002,
          -0.1349710375070572
        ],
        [
          -0.2190357744693756,
          0.2063082903623581,
          -0.20770636200904846
        ],
        [
          -0.18895815312862396,
          -0.15218904614448547,
          -0.1618078500032425
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0013201733864843844,
          -0.0009150799550116063,
          -0.001411710288375616,
          -0.0022147397976368666
        ],
        [
          0.0048750995285808995,
          0.0058890237510204144,
          0.005815204868093122,
          0.0040462605189532
        ]
      ],
      "failures": 0,
      "ended": 44,
      "zero_force_vector_RMSE_N": 5.469425201416016
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.707496166229248,
    "body_xy_velocity_change_RMS_m_s2": 1.7689456939697266,
    "wheel_speed_delta_RMS_rad_s": 2.7483744621276855,
    "action_delta_RMS": 0.2188311517238617
  },
  "wheel_position_body_mean_m": [
    [
      0.7692912220954895,
      0.15117934346199036,
      -0.12455322593450546
    ],
    [
      0.3126051425933838,
      -0.2173972874879837,
      -0.13593648374080658
    ],
    [
      -0.2196081280708313,
      0.20693430304527283,
      -0.21402552723884583
    ],
    [
      -0.19180609285831451,
      -0.14364278316497803,
      -0.1675538271665573
    ]
  ],
  "leg_velocity_rms": 0.6556769609451294,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 1.2132647530165912
}
```

## M10000 force seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.3046 | 0.2433 | 0.3253 | 0.3110 | 0.7390 | 0.0985 |
| turn | 0.2921 | 0.4164 | 0.3388 | 0.3340 | 0.7394 | 0.1013 |
| stop | 0.1183 | 0.1445 | 0.3115 | 0.3076 | 0.7196 | 0.1153 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 37680,
      "xy_vector_RMSE_m_s": 0.30460816621780396,
      "yaw_RMSE_rad_s": 0.2432613968849182,
      "raw_ee_position_vector_RMSE_m": 0.3253287076950073,
      "force_offset_ee_position_vector_RMSE_m": 0.3109961748123169,
      "ee_orientation_angle_RMSE_rad": 0.7389844059944153,
      "ee_position_P95_P99_m": [
        0.6071033269166947,
        0.8100147545337668
      ],
      "ee_offset_P95_P99_m": [
        0.5585688740015029,
        0.806026925444603
      ],
      "ee_orientation_P95_rad": 1.5098015069961541,
      "force_vector_RMSE_N": 10.585867881774902,
      "zero_base_force_estimation_RMSE_N": 2.7911892175325193e-06,
      "nonzero_force_rows": 30107,
      "nonzero_force_vector_RMSE_N": 11.702780723571777,
      "four_wheel_contact_fraction": 0.09854033970276009,
      "per_wheel_contact_fraction": [
        0.4934978768577495,
        0.37707006369426754,
        0.42789278131634817,
        0.4412420382165605
      ],
      "wheel_speed_RMS_rad_s": 7.716742515563965,
      "wheel_action_RMS": 4.308619499206543,
      "unclipped_policy_wheel_action_RMS": 4.308619499206543,
      "wheel_target_clipped_any_fraction": 0.0036093418259023355,
      "wheel_torque_saturation_axis_fraction": 0.04793657112526539,
      "wheel_position_body_mean_m": [
        [
          0.7700324654579163,
          0.15617679059505463,
          -0.11650171875953674
        ],
        [
          0.312985360622406,
          -0.21642746031284332,
          -0.13079200685024261
        ],
        [
          -0.22746913135051727,
          0.19351215660572052,
          -0.21612463891506195
        ],
        [
          -0.20310913026332855,
          -0.14703546464443207,
          -0.17638710141181946
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0005156894284300507,
          -0.00030150634644087425,
          2.0916573703289032e-05,
          -0.0008275198296178133
        ],
        [
          0.006350170588120817,
          0.012290074098855075,
          0.03407387454062692,
          0.005183185584843156
        ]
      ],
      "failures": 0,
      "ended": 26,
      "zero_force_vector_RMSE_N": 3.61812424659729
    },
    "turn": {
      "rows": 77303,
      "xy_vector_RMSE_m_s": 0.29208987951278687,
      "yaw_RMSE_rad_s": 0.4164130985736847,
      "raw_ee_position_vector_RMSE_m": 0.3387869596481323,
      "force_offset_ee_position_vector_RMSE_m": 0.33403417468070984,
      "ee_orientation_angle_RMSE_rad": 0.7394077181816101,
      "ee_position_P95_P99_m": [
        0.634646427631378,
        0.9222898483276362
      ],
      "ee_offset_P95_P99_m": [
        0.6214631855487823,
        0.8200549507141106
      ],
      "ee_orientation_P95_rad": 1.5903492212295531,
      "force_vector_RMSE_N": 10.585956573486328,
      "zero_base_force_estimation_RMSE_N": 2.8864433261333033e-06,
      "nonzero_force_rows": 59143,
      "nonzero_force_vector_RMSE_N": 11.922175407409668,
      "four_wheel_contact_fraction": 0.10127679391485453,
      "per_wheel_contact_fraction": [
        0.5137704875619317,
        0.38019223057319895,
        0.41500329870768277,
        0.4391291411717527
      ],
      "wheel_speed_RMS_rad_s": 7.564685821533203,
      "wheel_action_RMS": 4.529453754425049,
      "unclipped_policy_wheel_action_RMS": 4.529453754425049,
      "wheel_target_clipped_any_fraction": 0.004631126864416646,
      "wheel_torque_saturation_axis_fraction": 0.06135596289924065,
      "wheel_position_body_mean_m": [
        [
          0.7695052623748779,
          0.15245313942432404,
          -0.12206610292196274
        ],
        [
          0.3134687542915344,
          -0.21748092770576477,
          -0.13204270601272583
        ],
        [
          -0.2349431812763214,
          0.19351467490196228,
          -0.21504607796669006
        ],
        [
          -0.20493128895759583,
          -0.14080338180065155,
          -0.1753576397895813
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0004595107212662696,
          0.0002156895399093627,
          0.0005459755193442106,
          -0.0006730953417718412
        ],
        [
          0.0066050079651176884,
          0.02010093806684013,
          0.057772531360387784,
          0.005042653670534487
        ]
      ],
      "failures": 5,
      "ended": 78,
      "zero_force_vector_RMSE_N": 3.7566590309143066
    },
    "stop": {
      "rows": 61017,
      "xy_vector_RMSE_m_s": 0.11832781881093979,
      "yaw_RMSE_rad_s": 0.14452768862247467,
      "raw_ee_position_vector_RMSE_m": 0.3115420341491699,
      "force_offset_ee_position_vector_RMSE_m": 0.3075800836086273,
      "ee_orientation_angle_RMSE_rad": 0.7195771336555481,
      "ee_position_P95_P99_m": [
        0.5922607898712158,
        0.7966989827156062
      ],
      "ee_offset_P95_P99_m": [
        0.5725712895393371,
        0.7486861515045165
      ],
      "ee_orientation_P95_rad": 1.551026344299316,
      "force_vector_RMSE_N": 10.726404190063477,
      "zero_base_force_estimation_RMSE_N": 2.6655995952751255e-06,
      "nonzero_force_rows": 47720,
      "nonzero_force_vector_RMSE_N": 12.010449409484863,
      "four_wheel_contact_fraction": 0.1152629595030893,
      "per_wheel_contact_fraction": [
        0.5267384499401806,
        0.4038874412049101,
        0.45067767999082226,
        0.42537325663339726
      ],
      "wheel_speed_RMS_rad_s": 3.7580761909484863,
      "wheel_action_RMS": 3.3254966735839844,
      "unclipped_policy_wheel_action_RMS": 3.3254966735839844,
      "wheel_target_clipped_any_fraction": 1.6388875231492864e-05,
      "wheel_torque_saturation_axis_fraction": 0.035342609436714356,
      "wheel_position_body_mean_m": [
        [
          0.7709800004959106,
          0.15414634346961975,
          -0.11989347636699677
        ],
        [
          0.31989097595214844,
          -0.21744753420352936,
          -0.13238972425460815
        ],
        [
          -0.22986005246639252,
          0.19820243120193481,
          -0.21147912740707397
        ],
        [
          -0.19780020415782928,
          -0.1494777351617813,
          -0.17134977877140045
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0013698588684201238,
          -0.0009551491239108145,
          -0.0010456509189680219,
          -0.002117125205695629
        ],
        [
          0.005391211070120331,
          0.008997958108782763,
          0.014638370797038053,
          0.0042636669352650635
        ]
      ],
      "failures": 3,
      "ended": 32,
      "zero_force_vector_RMSE_N": 3.206371545791626
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.7062788009643555,
    "body_xy_velocity_change_RMS_m_s2": 1.7634456157684326,
    "wheel_speed_delta_RMS_rad_s": 2.8138561248779297,
    "action_delta_RMS": 0.2128327190876007
  },
  "wheel_position_body_mean_m": [
    [
      0.7701555490493774,
      0.15383774042129517,
      -0.1201220378279686
    ],
    [
      0.31559765338897705,
      -0.21724534034729004,
      -0.13189511001110077
    ],
    [
      -0.2315809428691864,
      0.19514063000679016,
      -0.21404123306274414
    ],
    [
      -0.20207057893276215,
      -0.14514358341693878,
      -0.17418892681598663
    ]
  ],
  "leg_velocity_rms": 0.677676796913147,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 2.833272310672273
}
```

## M10000 noforce seed2

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.2873 | 0.1887 | 0.2192 | 0.2192 | 0.5040 | 0.0774 |
| turn | 0.2758 | 0.3769 | 0.2317 | 0.2317 | 0.5024 | 0.0872 |
| stop | 0.0903 | 0.0985 | 0.2068 | 0.2068 | 0.4690 | 0.0748 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 38232,
      "xy_vector_RMSE_m_s": 0.2873164415359497,
      "yaw_RMSE_rad_s": 0.18871654570102692,
      "raw_ee_position_vector_RMSE_m": 0.21917100250720978,
      "force_offset_ee_position_vector_RMSE_m": 0.21917100250720978,
      "ee_orientation_angle_RMSE_rad": 0.5039809346199036,
      "ee_position_P95_P99_m": [
        0.4015400826930997,
        0.4795003405213357
      ],
      "ee_offset_P95_P99_m": [
        0.4015400826930997,
        0.4795003405213357
      ],
      "ee_orientation_P95_rad": 0.8480418980121611,
      "force_vector_RMSE_N": 3.5758163928985596,
      "zero_base_force_estimation_RMSE_N": 2.132497911588871e-06,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.07736974262397991,
      "per_wheel_contact_fraction": [
        0.5051527516216782,
        0.4002144800167399,
        0.44290123456790126,
        0.4121939736346516
      ],
      "wheel_speed_RMS_rad_s": 7.196901321411133,
      "wheel_action_RMS": 4.065485000610352,
      "unclipped_policy_wheel_action_RMS": 4.065485000610352,
      "wheel_target_clipped_any_fraction": 0.0053358443188951665,
      "wheel_torque_saturation_axis_fraction": 0.03780864197530864,
      "wheel_position_body_mean_m": [
        [
          0.7720494866371155,
          0.15563693642616272,
          -0.11803209781646729
        ],
        [
          0.3113783895969391,
          -0.2201523333787918,
          -0.13483555614948273
        ],
        [
          -0.21515540778636932,
          0.21017339825630188,
          -0.21659786999225616
        ],
        [
          -0.18942877650260925,
          -0.13478344678878784,
          -0.16979271173477173
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0008117992617189887,
          -0.0005998332425951967,
          -0.00034312747011426906,
          -0.000978068271651864
        ],
        [
          0.005528729942045169,
          0.008966038791462764,
          0.013714267050847386,
          0.005015169103629887
        ]
      ],
      "failures": 0,
      "ended": 18,
      "zero_force_vector_RMSE_N": 3.5758163928985596
    },
    "turn": {
      "rows": 82275,
      "xy_vector_RMSE_m_s": 0.2758106589317322,
      "yaw_RMSE_rad_s": 0.37685078382492065,
      "raw_ee_position_vector_RMSE_m": 0.2316880226135254,
      "force_offset_ee_position_vector_RMSE_m": 0.2316880226135254,
      "ee_orientation_angle_RMSE_rad": 0.5024492740631104,
      "ee_position_P95_P99_m": [
        0.42489622533321386,
        0.5379863893985742
      ],
      "ee_offset_P95_P99_m": [
        0.42489622533321386,
        0.5379863893985742
      ],
      "ee_orientation_P95_rad": 0.80036381483078,
      "force_vector_RMSE_N": 3.6970202922821045,
      "zero_base_force_estimation_RMSE_N": 1.979845364985522e-06,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.0872075357034336,
      "per_wheel_contact_fraction": [
        0.5023275600121544,
        0.4026496505621392,
        0.4474506229109693,
        0.4050075964752355
      ],
      "wheel_speed_RMS_rad_s": 7.320430755615234,
      "wheel_action_RMS": 4.060064315795898,
      "unclipped_policy_wheel_action_RMS": 4.060064315795898,
      "wheel_target_clipped_any_fraction": 0.0043026435733819505,
      "wheel_torque_saturation_axis_fraction": 0.04157398966879368,
      "wheel_position_body_mean_m": [
        [
          0.7698643803596497,
          0.14911694824695587,
          -0.12523043155670166
        ],
        [
          0.3137246370315552,
          -0.2200717180967331,
          -0.1377563327550888
        ],
        [
          -0.2219119369983673,
          0.21183492243289948,
          -0.2192188948392868
        ],
        [
          -0.19379042088985443,
          -0.13779029250144958,
          -0.17262811958789825
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.000983654744923115,
          -0.0007403609156608586,
          -0.0007160415989346802,
          -0.001163231655955315
        ],
        [
          0.0055761731229722515,
          0.00774086088314655,
          0.011907295099925266,
          0.005202565621584655
        ]
      ],
      "failures": 0,
      "ended": 68,
      "zero_force_vector_RMSE_N": 3.6970202922821045
    },
    "stop": {
      "rows": 55493,
      "xy_vector_RMSE_m_s": 0.09025928378105164,
      "yaw_RMSE_rad_s": 0.09846536070108414,
      "raw_ee_position_vector_RMSE_m": 0.20675228536128998,
      "force_offset_ee_position_vector_RMSE_m": 0.20675228536128998,
      "ee_orientation_angle_RMSE_rad": 0.46897658705711365,
      "ee_position_P95_P99_m": [
        0.3701846003532408,
        0.48304044008255004
      ],
      "ee_offset_P95_P99_m": [
        0.3701846003532408,
        0.48304044008255004
      ],
      "ee_orientation_P95_rad": 0.7386082172393795,
      "force_vector_RMSE_N": 3.414062738418579,
      "zero_base_force_estimation_RMSE_N": 1.8585577663543518e-06,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.07482024759879624,
      "per_wheel_contact_fraction": [
        0.491377290829474,
        0.42538698574594996,
        0.46685167498603425,
        0.3663164723478637
      ],
      "wheel_speed_RMS_rad_s": 3.03498911857605,
      "wheel_action_RMS": 2.7344484329223633,
      "unclipped_policy_wheel_action_RMS": 2.7344484329223633,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.0057124321986556864,
      "wheel_position_body_mean_m": [
        [
          0.7724850177764893,
          0.15093417465686798,
          -0.12180272489786148
        ],
        [
          0.31585535407066345,
          -0.21993429958820343,
          -0.1367957890033722
        ],
        [
          -0.2149849236011505,
          0.20820727944374084,
          -0.209554061293602
        ],
        [
          -0.18523629009723663,
          -0.14571991562843323,
          -0.16525550186634064
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0016675575077533724,
          -0.0018371187523007395,
          -0.0020922030042856933,
          -0.0021580851171165705
        ],
        [
          0.0048669146783649865,
          0.004458723869174716,
          0.005278024777770039,
          0.0038965935111045786
        ]
      ],
      "failures": 0,
      "ended": 42,
      "zero_force_vector_RMSE_N": 3.414062738418579
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.6899608373641968,
    "body_xy_velocity_change_RMS_m_s2": 1.737335443496704,
    "wheel_speed_delta_RMS_rad_s": 2.7022387981414795,
    "action_delta_RMS": 0.21812385320663452
  },
  "wheel_position_body_mean_m": [
    [
      0.7712021470069885,
      0.15110565721988678,
      -0.12258675694465637
    ],
    [
      0.31388524174690247,
      -0.22004163265228271,
      -0.13681793212890625
    ],
    [
      -0.21826143562793732,
      0.2103285938501358,
      -0.21560513973236084
    ],
    [
      -0.19014622271060944,
      -0.13963572680950165,
      -0.1696878969669342
    ]
  ],
  "leg_velocity_rms": 0.6433060169219971,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 1.1496335312971344
}
```

## M10000 noforce seed3

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.2884 | 0.1969 | 0.2257 | 0.2257 | 0.4789 | 0.0653 |
| turn | 0.2915 | 0.3872 | 0.2288 | 0.2288 | 0.4879 | 0.0624 |
| stop | 0.0864 | 0.0957 | 0.2007 | 0.2007 | 0.4570 | 0.0715 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 32513,
      "xy_vector_RMSE_m_s": 0.28842151165008545,
      "yaw_RMSE_rad_s": 0.1968676894903183,
      "raw_ee_position_vector_RMSE_m": 0.22568917274475098,
      "force_offset_ee_position_vector_RMSE_m": 0.22568917274475098,
      "ee_orientation_angle_RMSE_rad": 0.4789355993270874,
      "ee_position_P95_P99_m": [
        0.40278420448303187,
        0.5221120762825013
      ],
      "ee_offset_P95_P99_m": [
        0.40278420448303187,
        0.5221120762825013
      ],
      "ee_orientation_P95_rad": 0.8176329970359802,
      "force_vector_RMSE_N": 3.716801643371582,
      "zero_base_force_estimation_RMSE_N": 2.1104356164869387e-06,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.06526620121182296,
      "per_wheel_contact_fraction": [
        0.48961953680066433,
        0.3881216744071602,
        0.4204164488050933,
        0.398671300710485
      ],
      "wheel_speed_RMS_rad_s": 6.8045806884765625,
      "wheel_action_RMS": 4.032459735870361,
      "unclipped_policy_wheel_action_RMS": 4.032459735870361,
      "wheel_target_clipped_any_fraction": 0.0014148186879094516,
      "wheel_torque_saturation_axis_fraction": 0.04375173007719989,
      "wheel_position_body_mean_m": [
        [
          0.7687206268310547,
          0.15098199248313904,
          -0.12780018150806427
        ],
        [
          0.3139748275279999,
          -0.2191062867641449,
          -0.13939180970191956
        ],
        [
          -0.22005091607570648,
          0.2088042050600052,
          -0.21938616037368774
        ],
        [
          -0.19203661382198334,
          -0.13918480277061462,
          -0.1734158992767334
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.001451386958360672,
          -0.0008010657131671903,
          -0.0009417350962758059,
          -0.0013733991608023645
        ],
        [
          0.005474429021822278,
          0.009613888677209585,
          0.013912935775704578,
          0.005302309524267894
        ]
      ],
      "failures": 0,
      "ended": 30,
      "zero_force_vector_RMSE_N": 3.716801643371582
    },
    "turn": {
      "rows": 87983,
      "xy_vector_RMSE_m_s": 0.29149752855300903,
      "yaw_RMSE_rad_s": 0.38722580671310425,
      "raw_ee_position_vector_RMSE_m": 0.228811576962471,
      "force_offset_ee_position_vector_RMSE_m": 0.228811576962471,
      "ee_orientation_angle_RMSE_rad": 0.4879068434238434,
      "ee_position_P95_P99_m": [
        0.4158204376697539,
        0.520756250619888
      ],
      "ee_offset_P95_P99_m": [
        0.4158204376697539,
        0.520756250619888
      ],
      "ee_orientation_P95_rad": 0.7966099321842188,
      "force_vector_RMSE_N": 4.076578617095947,
      "zero_base_force_estimation_RMSE_N": 2.07570951715752e-06,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.06240978370821636,
      "per_wheel_contact_fraction": [
        0.4758191923439755,
        0.387893115715536,
        0.41739881568030185,
        0.3959287589648
      ],
      "wheel_speed_RMS_rad_s": 7.207607746124268,
      "wheel_action_RMS": 4.123851776123047,
      "unclipped_policy_wheel_action_RMS": 4.123851776123047,
      "wheel_target_clipped_any_fraction": 0.003364286282577316,
      "wheel_torque_saturation_axis_fraction": 0.04221270018071673,
      "wheel_position_body_mean_m": [
        [
          0.7683618664741516,
          0.14815481007099152,
          -0.1314835548400879
        ],
        [
          0.31299149990081787,
          -0.22052329778671265,
          -0.13948427140712738
        ],
        [
          -0.2190711796283722,
          0.20712648332118988,
          -0.21918773651123047
        ],
        [
          -0.19021183252334595,
          -0.13852906227111816,
          -0.17298606038093567
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0015932725463062526,
          -0.0010932222753763203,
          -0.0009268939122557638,
          -0.0018079451844096178
        ],
        [
          0.005435921717435121,
          0.008834150575101373,
          0.014258337154984452,
          0.005227926298975944
        ]
      ],
      "failures": 0,
      "ended": 60,
      "zero_force_vector_RMSE_N": 4.076578617095947
    },
    "stop": {
      "rows": 55504,
      "xy_vector_RMSE_m_s": 0.08637883514165878,
      "yaw_RMSE_rad_s": 0.09570556879043579,
      "raw_ee_position_vector_RMSE_m": 0.20066802203655243,
      "force_offset_ee_position_vector_RMSE_m": 0.20066802203655243,
      "ee_orientation_angle_RMSE_rad": 0.45696231722831726,
      "ee_position_P95_P99_m": [
        0.3756390035152433,
        0.46797802895307544
      ],
      "ee_offset_P95_P99_m": [
        0.3756390035152433,
        0.46797802895307544
      ],
      "ee_orientation_P95_rad": 0.735361036658287,
      "force_vector_RMSE_N": 3.6236777305603027,
      "zero_base_force_estimation_RMSE_N": 1.8377928654444986e-06,
      "nonzero_force_rows": 0,
      "nonzero_force_vector_RMSE_N": null,
      "four_wheel_contact_fraction": 0.07147232631882387,
      "per_wheel_contact_fraction": [
        0.4835147016431248,
        0.42514053041222255,
        0.4646511963101758,
        0.38406240991640245
      ],
      "wheel_speed_RMS_rad_s": 2.872607946395874,
      "wheel_action_RMS": 2.7202835083007812,
      "unclipped_policy_wheel_action_RMS": 2.7202835083007812,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.002990775439607956,
      "wheel_position_body_mean_m": [
        [
          0.7718832492828369,
          0.15012019872665405,
          -0.12432724982500076
        ],
        [
          0.3142054080963135,
          -0.21536530554294586,
          -0.13956502079963684
        ],
        [
          -0.21504059433937073,
          0.20862071216106415,
          -0.20967532694339752
        ],
        [
          -0.18379652500152588,
          -0.14828868210315704,
          -0.1652497947216034
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0024973080633208153,
          -0.002480296124704182,
          -0.002359576518647373,
          -0.002693070680834353
        ],
        [
          0.004496389936655759,
          0.005196653841994703,
          0.004512456485070287,
          0.0038675825013779084
        ]
      ],
      "failures": 0,
      "ended": 38,
      "zero_force_vector_RMSE_N": 3.6236777305603027
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.7204381227493286,
    "body_xy_velocity_change_RMS_m_s2": 1.7631813287734985,
    "wheel_speed_delta_RMS_rad_s": 2.608319044113159,
    "action_delta_RMS": 0.21632356941699982
  },
  "wheel_position_body_mean_m": [
    [
      0.7695753574371338,
      0.149297297000885,
      -0.12854525446891785
    ],
    [
      0.3135577142238617,
      -0.21863573789596558,
      -0.13949237763881683
    ],
    [
      -0.21798382699489594,
      0.20790651440620422,
      -0.2162245810031891
    ],
    [
      -0.1885272115468979,
      -0.14172689616680145,
      -0.17062412202358246
    ]
  ],
  "leg_velocity_rms": 0.659155547618866,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 1.4325862556561086
}
```

## M10000 force seed2

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.3209 | 0.2393 | 0.3363 | 0.3268 | 0.7549 | 0.0693 |
| turn | 0.3034 | 0.4211 | 0.3395 | 0.3355 | 0.7605 | 0.0560 |
| stop | 0.1145 | 0.1463 | 0.3282 | 0.3194 | 0.7819 | 0.0951 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 39280,
      "xy_vector_RMSE_m_s": 0.3208952248096466,
      "yaw_RMSE_rad_s": 0.23927921056747437,
      "raw_ee_position_vector_RMSE_m": 0.336297869682312,
      "force_offset_ee_position_vector_RMSE_m": 0.32680758833885193,
      "ee_orientation_angle_RMSE_rad": 0.7548779845237732,
      "ee_position_P95_P99_m": [
        0.6272979885339737,
        0.8414052230119705
      ],
      "ee_offset_P95_P99_m": [
        0.5845088183879849,
        0.8465001255273812
      ],
      "ee_orientation_P95_rad": 1.60010871887207,
      "force_vector_RMSE_N": 12.533491134643555,
      "zero_base_force_estimation_RMSE_N": 2.8554009077197406e-06,
      "nonzero_force_rows": 32678,
      "nonzero_force_vector_RMSE_N": 13.562189102172852,
      "four_wheel_contact_fraction": 0.06932281059063136,
      "per_wheel_contact_fraction": [
        0.4805244399185336,
        0.3719704684317719,
        0.404989816700611,
        0.3870926680244399
      ],
      "wheel_speed_RMS_rad_s": 7.277462005615234,
      "wheel_action_RMS": 4.065208911895752,
      "unclipped_policy_wheel_action_RMS": 4.065208911895752,
      "wheel_target_clipped_any_fraction": 0.002011201629327902,
      "wheel_torque_saturation_axis_fraction": 0.04463467413441955,
      "wheel_position_body_mean_m": [
        [
          0.7697043418884277,
          0.15339677035808563,
          -0.1227678656578064
        ],
        [
          0.3180011808872223,
          -0.21858452260494232,
          -0.13392020761966705
        ],
        [
          -0.22736778855323792,
          0.1870618611574173,
          -0.21295441687107086
        ],
        [
          -0.20414553582668304,
          -0.15054258704185486,
          -0.17591865360736847
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0009420004207640886,
          -0.0006512384163215763,
          -0.0004495577717898414,
          -0.0010804206784814597
        ],
        [
          0.005916835274547337,
          0.014403066906146534,
          0.03724407402425999,
          0.005467124568298458
        ]
      ],
      "failures": 0,
      "ended": 22,
      "zero_force_vector_RMSE_N": 4.9209136962890625
    },
    "turn": {
      "rows": 87179,
      "xy_vector_RMSE_m_s": 0.30336707830429077,
      "yaw_RMSE_rad_s": 0.4210895299911499,
      "raw_ee_position_vector_RMSE_m": 0.33946648240089417,
      "force_offset_ee_position_vector_RMSE_m": 0.33552417159080505,
      "ee_orientation_angle_RMSE_rad": 0.7604799270629883,
      "ee_position_P95_P99_m": [
        0.6601275980472564,
        0.9394546842575074
      ],
      "ee_offset_P95_P99_m": [
        0.6059427320957178,
        0.8732652270793916
      ],
      "ee_orientation_P95_rad": 1.6364981055259686,
      "force_vector_RMSE_N": 15.36831283569336,
      "zero_base_force_estimation_RMSE_N": 3.400651621632278e-06,
      "nonzero_force_rows": 70616,
      "nonzero_force_vector_RMSE_N": 16.981935501098633,
      "four_wheel_contact_fraction": 0.05597678339967194,
      "per_wheel_contact_fraction": [
        0.4728202892898519,
        0.3553952213262368,
        0.3987886991133186,
        0.38636598263343236
      ],
      "wheel_speed_RMS_rad_s": 7.7438178062438965,
      "wheel_action_RMS": 4.407740116119385,
      "unclipped_policy_wheel_action_RMS": 4.407740116119385,
      "wheel_target_clipped_any_fraction": 0.0070429805343029854,
      "wheel_torque_saturation_axis_fraction": 0.05518530838848806,
      "wheel_position_body_mean_m": [
        [
          0.7708287239074707,
          0.15454035997390747,
          -0.12070892006158829
        ],
        [
          0.31296128034591675,
          -0.2185959368944168,
          -0.13343526422977448
        ],
        [
          -0.23109647631645203,
          0.19865520298480988,
          -0.21687640249729156
        ],
        [
          -0.19967521727085114,
          -0.14061839878559113,
          -0.1761936992406845
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0012100638076663018,
          -0.0006815274059772496,
          -0.0005795967206358912,
          -0.001597967706620693
        ],
        [
          0.006206933178007597,
          0.018978578012436628,
          0.02603210690617557,
          0.004914558399468658
        ]
      ],
      "failures": 5,
      "ended": 61,
      "zero_force_vector_RMSE_N": 3.6914634704589844
    },
    "stop": {
      "rows": 49541,
      "xy_vector_RMSE_m_s": 0.11452825367450714,
      "yaw_RMSE_rad_s": 0.14627796411514282,
      "raw_ee_position_vector_RMSE_m": 0.32824307680130005,
      "force_offset_ee_position_vector_RMSE_m": 0.31943783164024353,
      "ee_orientation_angle_RMSE_rad": 0.781943142414093,
      "ee_position_P95_P99_m": [
        0.62562096118927,
        0.841919195652008
      ],
      "ee_offset_P95_P99_m": [
        0.5795714259147644,
        0.8091588020324706
      ],
      "ee_orientation_P95_rad": 1.7789678573608398,
      "force_vector_RMSE_N": 11.225472450256348,
      "zero_base_force_estimation_RMSE_N": 2.637839315866586e-06,
      "nonzero_force_rows": 40640,
      "nonzero_force_vector_RMSE_N": 12.184586524963379,
      "four_wheel_contact_fraction": 0.09509295331139864,
      "per_wheel_contact_fraction": [
        0.5022708463696736,
        0.39534930663490847,
        0.424295028360348,
        0.3950868977210795
      ],
      "wheel_speed_RMS_rad_s": 3.9308371543884277,
      "wheel_action_RMS": 3.367612600326538,
      "unclipped_policy_wheel_action_RMS": 3.367612600326538,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.039896247552532245,
      "wheel_position_body_mean_m": [
        [
          0.7716577053070068,
          0.1536521166563034,
          -0.1192728728055954
        ],
        [
          0.31889134645462036,
          -0.21718202531337738,
          -0.1328001767396927
        ],
        [
          -0.23142357170581818,
          0.19830749928951263,
          -0.21326978504657745
        ],
        [
          -0.19302931427955627,
          -0.14675675332546234,
          -0.1727776825428009
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0012911722296848893,
          -0.0009693348407745356,
          -0.0013119577197358012,
          -0.0018125240411609412
        ],
        [
          0.005595596972852945,
          0.01227929025888443,
          0.01667157933115959,
          0.0040202876552939415
        ]
      ],
      "failures": 0,
      "ended": 50,
      "zero_force_vector_RMSE_N": 4.8472723960876465
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.736858606338501,
    "body_xy_velocity_change_RMS_m_s2": 1.7883669137954712,
    "wheel_speed_delta_RMS_rad_s": 2.855156898498535,
    "action_delta_RMS": 0.21165864169597626
  },
  "wheel_position_body_mean_m": [
    [
      0.7708752751350403,
      0.15403419733047485,
      -0.12076488137245178
    ],
    [
      0.315755158662796,
      -0.21819619834423065,
      -0.13336391746997833
    ],
    [
      -0.2303544282913208,
      0.19596992433071136,
      -0.2149859517812729
    ],
    [
      -0.1987997144460678,
      -0.14456027746200562,
      -0.1751696914434433
    ]
  ],
  "leg_velocity_rms": 0.6765687465667725,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 2.6900657250404145
}
```

## M10000 force seed3

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.3029 | 0.2223 | 0.3245 | 0.3159 | 0.6701 | 0.0355 |
| turn | 0.3056 | 0.4133 | 0.3418 | 0.3330 | 0.7722 | 0.0593 |
| stop | 0.1145 | 0.1454 | 0.3305 | 0.3149 | 0.7427 | 0.0732 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 41241,
      "xy_vector_RMSE_m_s": 0.3029463589191437,
      "yaw_RMSE_rad_s": 0.22228878736495972,
      "raw_ee_position_vector_RMSE_m": 0.32450369000434875,
      "force_offset_ee_position_vector_RMSE_m": 0.3158879280090332,
      "ee_orientation_angle_RMSE_rad": 0.6701449751853943,
      "ee_position_P95_P99_m": [
        0.5993086099624634,
        0.8246500134468073
      ],
      "ee_offset_P95_P99_m": [
        0.5887104868888855,
        0.7858032345771789
      ],
      "ee_orientation_P95_rad": 1.3682197332382202,
      "force_vector_RMSE_N": 10.625194549560547,
      "zero_base_force_estimation_RMSE_N": 2.7375681384000927e-06,
      "nonzero_force_rows": 33518,
      "nonzero_force_vector_RMSE_N": 11.650978088378906,
      "four_wheel_contact_fraction": 0.035474406537183874,
      "per_wheel_contact_fraction": [
        0.4707208845566305,
        0.35464707451322713,
        0.39919012633059336,
        0.37256613564171576
      ],
      "wheel_speed_RMS_rad_s": 6.767919540405273,
      "wheel_action_RMS": 4.201716423034668,
      "unclipped_policy_wheel_action_RMS": 4.201716423034668,
      "wheel_target_clipped_any_fraction": 0.00397662520307461,
      "wheel_torque_saturation_axis_fraction": 0.05114449213161659,
      "wheel_position_body_mean_m": [
        [
          0.7709716558456421,
          0.1520313024520874,
          -0.12632377445697784
        ],
        [
          0.31208696961402893,
          -0.21398520469665527,
          -0.13991427421569824
        ],
        [
          -0.23484520614147186,
          0.18907354772090912,
          -0.21269097924232483
        ],
        [
          -0.20324864983558655,
          -0.1419348567724228,
          -0.17623579502105713
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0016690802201628687,
          -0.0015951476618647573,
          -0.0015431459620594973,
          -0.0021771301981061697
        ],
        [
          0.005580282546579838,
          0.013508927077054977,
          0.011981355845928191,
          0.004917928864306305
        ]
      ],
      "failures": 0,
      "ended": 29,
      "zero_force_vector_RMSE_N": 3.704448938369751
    },
    "turn": {
      "rows": 82638,
      "xy_vector_RMSE_m_s": 0.30562645196914673,
      "yaw_RMSE_rad_s": 0.4132523834705353,
      "raw_ee_position_vector_RMSE_m": 0.34177231788635254,
      "force_offset_ee_position_vector_RMSE_m": 0.33304017782211304,
      "ee_orientation_angle_RMSE_rad": 0.7722325325012207,
      "ee_position_P95_P99_m": [
        0.6323953986167903,
        0.900116339921952
      ],
      "ee_offset_P95_P99_m": [
        0.60685980618,
        0.8451164174079896
      ],
      "ee_orientation_P95_rad": 1.6439651548862442,
      "force_vector_RMSE_N": 11.599406242370605,
      "zero_base_force_estimation_RMSE_N": 3.044356844839058e-06,
      "nonzero_force_rows": 66586,
      "nonzero_force_vector_RMSE_N": 12.666768074035645,
      "four_wheel_contact_fraction": 0.059306856409884076,
      "per_wheel_contact_fraction": [
        0.4809288704954137,
        0.35609525883975895,
        0.40760909024903796,
        0.411033664899925
      ],
      "wheel_speed_RMS_rad_s": 7.622376441955566,
      "wheel_action_RMS": 4.61189079284668,
      "unclipped_policy_wheel_action_RMS": 4.61189079284668,
      "wheel_target_clipped_any_fraction": 0.012681817081729954,
      "wheel_torque_saturation_axis_fraction": 0.06238352815895835,
      "wheel_position_body_mean_m": [
        [
          0.7703706622123718,
          0.15429764986038208,
          -0.12162824720144272
        ],
        [
          0.31338241696357727,
          -0.21912461519241333,
          -0.1334131807088852
        ],
        [
          -0.23227828741073608,
          0.19866718351840973,
          -0.21742959320545197
        ],
        [
          -0.19764859974384308,
          -0.140580952167511,
          -0.17642465233802795
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0014126918301917615,
          -0.0006882326491177084,
          -0.0005359233089257034,
          -0.0015266719763167205
        ],
        [
          0.006133996612392362,
          0.022904745224863278,
          0.03948117543011902,
          0.005106270941905667
        ]
      ],
      "failures": 3,
      "ended": 66,
      "zero_force_vector_RMSE_N": 5.206346035003662
    },
    "stop": {
      "rows": 52121,
      "xy_vector_RMSE_m_s": 0.11447343975305557,
      "yaw_RMSE_rad_s": 0.14540143311023712,
      "raw_ee_position_vector_RMSE_m": 0.3305439352989197,
      "force_offset_ee_position_vector_RMSE_m": 0.3149094879627228,
      "ee_orientation_angle_RMSE_rad": 0.7426576614379883,
      "ee_position_P95_P99_m": [
        0.6441605091094971,
        0.8429174065589914
      ],
      "ee_offset_P95_P99_m": [
        0.5789251327514648,
        0.7510415673255932
      ],
      "ee_orientation_P95_rad": 1.5828857421875,
      "force_vector_RMSE_N": 10.109546661376953,
      "zero_base_force_estimation_RMSE_N": 2.7203129775443813e-06,
      "nonzero_force_rows": 39713,
      "nonzero_force_vector_RMSE_N": 11.408147811889648,
      "four_wheel_contact_fraction": 0.07315669307956486,
      "per_wheel_contact_fraction": [
        0.48159091345139193,
        0.4073406112699296,
        0.4329732737284396,
        0.3805375952111433
      ],
      "wheel_speed_RMS_rad_s": 3.734588861465454,
      "wheel_action_RMS": 3.2552542686462402,
      "unclipped_policy_wheel_action_RMS": 3.2552542686462402,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.02578615145526755,
      "wheel_position_body_mean_m": [
        [
          0.771767258644104,
          0.1553235799074173,
          -0.1199297234416008
        ],
        [
          0.3208766281604767,
          -0.2220531851053238,
          -0.1344185173511505
        ],
        [
          -0.22888989746570587,
          0.19702817499637604,
          -0.21614426374435425
        ],
        [
          -0.19242480397224426,
          -0.1501469761133194,
          -0.173753559589386
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0018753818050026893,
          -0.0020062228292226786,
          -0.0017338635027408598,
          -0.002541609704494477
        ],
        [
          0.005637188330292702,
          0.009378384575247764,
          0.008238129317760468,
          0.004426726959645748
        ]
      ],
      "failures": 0,
      "ended": 36,
      "zero_force_vector_RMSE_N": 3.57336688041687
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.752492904663086,
    "body_xy_velocity_change_RMS_m_s2": 1.812849521636963,
    "wheel_speed_delta_RMS_rad_s": 2.807361602783203,
    "action_delta_RMS": 0.21111953258514404
  },
  "wheel_position_body_mean_m": [
    [
      0.7709789872169495,
      0.15407133102416992,
      -0.12222487479448318
    ],
    [
      0.315297931432724,
      -0.21878746151924133,
      -0.13523215055465698
    ],
    [
      -0.2318774163722992,
      0.19593322277069092,
      -0.2159377634525299
    ],
    [
      -0.19741661846637726,
      -0.143730029463768,
      -0.1755901277065277
    ]
  ],
  "leg_velocity_rms": 0.6790410280227661,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 2.4488297627682347
}
```

## M10000 sequence seed1

| 分组 | XY RMSE | yaw RMSE | 原始EE | 偏移EE | 姿态 | 四轮带载比例 |
|---|---|---|---|---|---|---|
| roll | 0.1658 | 0.1505 | 0.1939 | 0.1867 | 0.3646 | 0.1029 |
| turn | 0.1743 | 0.3225 | 0.2117 | 0.2115 | 0.4065 | 0.1077 |
| stop | 0.1034 | 0.1251 | 0.2074 | 0.1985 | 0.4431 | 0.1136 |

完整指标原字段：

```json
{
  "regimes": {
    "roll": {
      "rows": 48000,
      "xy_vector_RMSE_m_s": 0.16576485335826874,
      "yaw_RMSE_rad_s": 0.15049436688423157,
      "raw_ee_position_vector_RMSE_m": 0.19390058517456055,
      "force_offset_ee_position_vector_RMSE_m": 0.18669605255126953,
      "ee_orientation_angle_RMSE_rad": 0.3645665645599365,
      "ee_position_P95_P99_m": [
        0.3530496656894684,
        0.588853113651276
      ],
      "ee_offset_P95_P99_m": [
        0.34084422886371607,
        0.5218723928928386
      ],
      "ee_orientation_P95_rad": 0.7096028596162796,
      "force_vector_RMSE_N": 5.668574333190918,
      "zero_base_force_estimation_RMSE_N": 1.961758471225039e-06,
      "nonzero_force_rows": 17131,
      "nonzero_force_vector_RMSE_N": 8.809170722961426,
      "four_wheel_contact_fraction": 0.10291666666666667,
      "per_wheel_contact_fraction": [
        0.47760416666666666,
        0.453125,
        0.49245833333333333,
        0.41833333333333333
      ],
      "wheel_speed_RMS_rad_s": 6.078700065612793,
      "wheel_action_RMS": 3.4784271717071533,
      "unclipped_policy_wheel_action_RMS": 3.4784271717071533,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.0218125,
      "wheel_position_body_mean_m": [
        [
          0.7754550576210022,
          0.1552812159061432,
          -0.11406108736991882
        ],
        [
          0.3152253031730652,
          -0.21576079726219177,
          -0.13605116307735443
        ],
        [
          -0.21051514148712158,
          0.2095436155796051,
          -0.2159873992204666
        ],
        [
          -0.17978842556476593,
          -0.1391342133283615,
          -0.1687069833278656
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.001123288462404162,
          -0.0008901719562709326,
          -0.0011481093801558018,
          -0.0009770211670547722
        ],
        [
          0.005144666076637797,
          0.006290108736604446,
          0.005641323250369167,
          0.005486852305009958
        ]
      ],
      "failures": 0,
      "ended": 0,
      "zero_force_vector_RMSE_N": 2.6266868114471436
    },
    "turn": {
      "rows": 48000,
      "xy_vector_RMSE_m_s": 0.17430531978607178,
      "yaw_RMSE_rad_s": 0.32246217131614685,
      "raw_ee_position_vector_RMSE_m": 0.2116822600364685,
      "force_offset_ee_position_vector_RMSE_m": 0.2115376889705658,
      "ee_orientation_angle_RMSE_rad": 0.40654757618904114,
      "ee_position_P95_P99_m": [
        0.3909437432885169,
        0.6266649037599568
      ],
      "ee_offset_P95_P99_m": [
        0.4239862188696861,
        0.6143886268138888
      ],
      "ee_orientation_P95_rad": 0.7032991170883175,
      "force_vector_RMSE_N": 6.064421653747559,
      "zero_base_force_estimation_RMSE_N": 2.0362988379929448e-06,
      "nonzero_force_rows": 17265,
      "nonzero_force_vector_RMSE_N": 9.34663200378418,
      "four_wheel_contact_fraction": 0.10766666666666666,
      "per_wheel_contact_fraction": [
        0.5020625,
        0.44829166666666664,
        0.4755,
        0.4048125
      ],
      "wheel_speed_RMS_rad_s": 5.184772491455078,
      "wheel_action_RMS": 3.920966625213623,
      "unclipped_policy_wheel_action_RMS": 3.920966625213623,
      "wheel_target_clipped_any_fraction": 0.00020833333333333335,
      "wheel_torque_saturation_axis_fraction": 0.05051041666666667,
      "wheel_position_body_mean_m": [
        [
          0.7691342234611511,
          0.15620017051696777,
          -0.1203513815999031
        ],
        [
          0.3288761377334595,
          -0.2187633514404297,
          -0.14054247736930847
        ],
        [
          -0.2124081552028656,
          0.20938585698604584,
          -0.21679620444774628
        ],
        [
          -0.19107583165168762,
          -0.1545034945011139,
          -0.17226186394691467
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0010962429270148276,
          -0.0010108451801352203,
          -0.00082651432370767,
          -0.0010861791018396618
        ],
        [
          0.006124283183133229,
          0.007873129362240432,
          0.0063927805740386185,
          0.005094799642451108
        ]
      ],
      "failures": 0,
      "ended": 64,
      "zero_force_vector_RMSE_N": 2.8919241428375244
    },
    "stop": {
      "rows": 48000,
      "xy_vector_RMSE_m_s": 0.10342595726251602,
      "yaw_RMSE_rad_s": 0.12508781254291534,
      "raw_ee_position_vector_RMSE_m": 0.2074168175458908,
      "force_offset_ee_position_vector_RMSE_m": 0.19847123324871063,
      "ee_orientation_angle_RMSE_rad": 0.4430733919143677,
      "ee_position_P95_P99_m": [
        0.45527738779783156,
        0.668635854125023
      ],
      "ee_offset_P95_P99_m": [
        0.4325227573513981,
        0.6252490252256403
      ],
      "ee_orientation_P95_rad": 0.8934587210416747,
      "force_vector_RMSE_N": 7.275748252868652,
      "zero_base_force_estimation_RMSE_N": 2.216906295871013e-06,
      "nonzero_force_rows": 18912,
      "nonzero_force_vector_RMSE_N": 11.134786605834961,
      "four_wheel_contact_fraction": 0.1135625,
      "per_wheel_contact_fraction": [
        0.4953958333333333,
        0.44758333333333333,
        0.49502083333333335,
        0.4199583333333333
      ],
      "wheel_speed_RMS_rad_s": 3.305429697036743,
      "wheel_action_RMS": 3.058344602584839,
      "unclipped_policy_wheel_action_RMS": 3.058344602584839,
      "wheel_target_clipped_any_fraction": 0.0,
      "wheel_torque_saturation_axis_fraction": 0.021776041666666666,
      "wheel_position_body_mean_m": [
        [
          0.7728147506713867,
          0.16020071506500244,
          -0.10966700315475464
        ],
        [
          0.32062000036239624,
          -0.21769702434539795,
          -0.13419930636882782
        ],
        [
          -0.21090202033519745,
          0.211379274725914,
          -0.21197979152202606
        ],
        [
          -0.18539190292358398,
          -0.1509653627872467,
          -0.16955384612083435
        ]
      ],
      "wheel_support_gap_lower_P50_P95_m": [
        [
          -0.0016348523180931807,
          -0.001426288562361151,
          -0.0018213040847331282,
          -0.002350765112787485
        ],
        [
          0.005382385407574459,
          0.00820078375237059,
          0.005253298813477154,
          0.004204311384819446
        ]
      ],
      "failures": 0,
      "ended": 64,
      "zero_force_vector_RMSE_N": 2.596970558166504
    }
  },
  "smoothness": {
    "world_xy_acc_RMS_m_s2": 1.5509024858474731,
    "body_xy_velocity_change_RMS_m_s2": 1.6009122133255005,
    "wheel_speed_delta_RMS_rad_s": 2.213073253631592,
    "action_delta_RMS": 0.20366936922073364
  },
  "wheel_position_body_mean_m": [
    [
      0.7725390791893005,
      0.15722736716270447,
      -0.11469262838363647
    ],
    [
      0.3215758502483368,
      -0.2174060046672821,
      -0.1369324028491974
    ],
    [
      -0.21127569675445557,
      0.2101009041070938,
      -0.21491865813732147
    ],
    [
      -0.1854199320077896,
      -0.1482006460428238,
      -0.170174703001976
    ]
  ],
  "leg_velocity_rms": 0.6277561783790588,
  "geometric_gap_above_2cm_after_age1s_axis_percent": 0.9457236842105263
}
```

