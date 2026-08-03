; RUN-DATA READY V5 CLEAN: Shielded Shared-policy MARL/Double DQN
; Includes corrected BehaviorSpace experiments, traffic-density scenarios,
; passage-time metrics, convergence plot variables, checkpoint guard, local safety shield notes, and cleaned final UI/code.
; Algorithm: Shielded Shared-policy Multi-Agent Double DQN.
; Goal: keep the NetLogo + Python-extension RL workflow, but use a 4-way
; unsignalized intersection where vehicles learn the policy themselves.
; No reservation controller, no hard-coded directional priority, no action override.
; Each car is an independent agent sharing one DOUBLE DQN policy network.
;
; === DOUBLE DQN (van Hasselt et al., 2016) ===
; Khác biệt chính so với DQN thuần:
;   DQN:        y = r + gamma * max_a Q_hat(s', a)          [cùng mạng chọn và đánh giá action]
;   Double DQN: a* = argmax_a Q(s', a)                      [Q_network chọn action tốt nhất]
;               y  = r + gamma * Q_hat(s', a*)              [Q_hat_network đánh giá giá trị]
; Lợi ích: giảm overestimation bias, ổn định hội tụ hơn trong môi trường giao thông phức tạp.

extensions [ py ]

breed [cars car]

patches-own [
  patch-type       ; "grass" | "road" | "conflict" | "stopline"
]

;;==============================================================
;; PHẦN 1 — KHAI BÁO BIẾN
;; globals: môi trường, Double DQN, metrics, shield
;; cars-own: vật lý, RL, tracking thời gian
;;==============================================================

globals [
  selected-car
  nb-cars-max

  number-of-lanes
  lanes


  car-lanes
  car-lanes-left
  car-lanes-right

  speed-max
  speed-min
  speed-sudden-stop
  speed-ratio

  collision-distance
  nb-collisions

  damaged-color
  damaged-inlane-duration-max
  damaged-inrescue-duration-max
  damaged-nb-cars-inlane

  change-lane-step
  move-rescue-lane-step

  prob-damaged-car
  prob-add-car
  prob-remove-car

  observation-max
  observation-distance
  observation-angle

  hidden-layer-size
  state-env
  ac-update-steps
  dqn-train-interval
  dqn-warmup-size

  ;; WEEK 04/05 - 17/05 deliverables: thống kê và checkpoint cho DQN.
  total-collisions
  total-successes
  total-wait-time
  total-reward
  avg-reward
  dqn-checkpoint-dir
  dqn-weights-file
  dqn-target-weights-file
  dqn-memory-file

  ;; MAY 2026 MARL/DQN training controls
  marl-mode                 ; "train" or "eval"
  marl-log-file
  marl-log-interval
  success-rate
  collision-rate
  throughput
  avg-wait-time
  avg-travel-time
  avg-clearance-time
  total-transit-time
  total-clearance-time
  completed-trips
  completed-clearance-trips
  total-shield-interventions
  dqn-memory-count
  dqn-eval-ready?          ; true khi đã train trong phiên hiện tại hoặc load được checkpoint

  road-half-width
  lane-offset
  conflict-half-width
  stop-line-offset
  reservation-window
  reserved-car-id

  ;; Evaluation counters by origin
  eval-success-N
  eval-success-S
  eval-success-E
  eval-success-W
  eval-collision-N
  eval-collision-S
  eval-collision-E
  eval-collision-W
  shield-enabled?
]

cars-own [
  speed
  speed-top
  target-lane
  patience
  damaged-inlane-duration
  damaged-inrescue-duration

  reward
  state
  action           ; 0 = accelerate, 1 = keep, 2 = decelerate, 3 = yield
  next-state

  origin           ; "N" | "S" | "E" | "W"
  route            ; "straight" | "left" | "right"
  phase            ; "approaching" | "waiting" | "crossing" | "exiting"
  dist-to-stop
  dist-to-center
  front-gap
  left-gap
  right-gap
  center-occupied?
  has-priority?
  waited-steps
  turn-done?
  collided?
  exit-bonus?
  spawn-tick
  entered-intersection-tick

  ;; Progress-based reward shaping, không phải bộ điều phối.
  ;; Dùng để agent tự học rằng đứng yên/không tiến về giao lộ là xấu.
  prev-dist-to-stop
  progress-to-stop

  ;; Lớp an toàn cục bộ của chính xe. Đây KHÔNG phải bộ điều phối trung tâm.
  ;; Nó chỉ mô phỏng ràng buộc vật lý: xe không được chồng lên xe khác.
  safety-brake?
  near-collision?

  ;; Nhường đường cục bộ dựa trên TTC.
  ;; Đây không phải bộ điều phối trung tâm: mỗi xe tự tính từ quan sát của nó.
  local-yield?
]

;;==============================================================
;; PHẦN 2 — THIẾT LẬP MÔI TRƯỜNG
;; setup, mật độ, vẽ đường, sinh xe
;;==============================================================

to setup
  clear-all

  if scenario != "Intersection" [ set scenario "Intersection" ]

  ;; Tháng 5/6: dùng đúng bài toán ngã tư 4 hướng, mỗi xe là một agent.
  ;; traffic-scenario dùng cho phần thực nghiệm đa lưu lượng: Low=4, Medium=6, High=8 xe.
  set number-of-lanes (number-of-lanes-way * 2 + 3)
  apply-traffic-scenario

  set speed-max 1.0
  set speed-min 0.0
  set speed-sudden-stop 0.05
  set speed-ratio 0.35

  set collision-distance 1.85
  set nb-collisions 0

  set damaged-color red
  set damaged-inlane-duration-max 1800
  set damaged-inrescue-duration-max 2700
  set damaged-nb-cars-inlane 0

  set change-lane-step 0.08
  set move-rescue-lane-step change-lane-step * 0.1

  set prob-damaged-car 0
  set prob-add-car 0.005
  set prob-remove-car 0

  set observation-max world-width / 2
  set observation-distance 2.5
  set observation-angle 60

  ;; Final report uses fixed 11-dimensional state; old 13-dimensional checkpoints must not be reused.
  set hidden-layer-size 36
  ;; Target network update interval được dùng trực tiếp trong Python.
  ;; Cố định 250 steps để tránh UI/logic bị lệch khi báo cáo.
  set ac-update-steps 250

  set road-half-width max (list 2 number-of-lanes-way)
  set lane-offset 1
  set conflict-half-width 2
    ;; Deadline final: decision/yield line is placed BEFORE the zebra-crossing, not on it.
  ;; Vehicles may yield before the crosswalk. Once they cross this line, clearance-speed
  ;; pushes them through the zebra/conflict area unless a direct physical overlap is predicted.
  ;; This is an environment geometry parameter, not a central traffic controller.
  set stop-line-offset (road-half-width + 1.8)
  set reservation-window 2.8
  set reserved-car-id -1
  set eval-success-N 0
  set eval-success-S 0
  set eval-success-E 0
  set eval-success-W 0
  set eval-collision-N 0
  set eval-collision-S 0
  set eval-collision-E 0
  set eval-collision-W 0

  ;; Metrics cho huấn luyện/evaluation.
  set total-collisions 0
  set total-successes 0
  set total-wait-time 0
  set total-reward 0
  set avg-reward 0
  set success-rate 0
  set collision-rate 0
  set throughput 0
  set avg-wait-time 0
  set avg-travel-time 0
  set avg-clearance-time 0
  set total-transit-time 0
  set total-clearance-time 0
  set completed-trips 0
  set completed-clearance-trips 0
  set total-shield-interventions 0
  set dqn-memory-count 0
  set dqn-eval-ready? false
  set shield-enabled? true

  ;; Train/Eval mode. Train để học, Eval để đo kết quả với epsilon = 0.
  set marl-mode "train"
  set marl-log-file "marl_training_log.csv"
  set marl-log-interval 100

  ;; Checkpoint DQN: lưu weights + replay memory để lần sau huấn luyện tiếp.
  set dqn-checkpoint-dir "checkpoints"
  set dqn-weights-file "checkpoints/dqn_q_network.weights.h5"
  set dqn-target-weights-file "checkpoints/dqn_q_hat_network.weights.h5"
  set dqn-memory-file "checkpoints/dqn_replay_memory.pkl"

  draw-road

  ;; FIX V4: initialize-car dùng ticks để gán spawn-tick.
  ;; Vì vậy phải reset-ticks trước khi sinh xe trong setup, nếu không NetLogo báo:
  ;; "The tick counter has not been started yet. Use RESET-TICKS."
  reset-ticks
  create-or-remove-cars
  ask cars [ perceive-self ]

  if any? cars [
    set selected-car one-of cars
    ask selected-car [ set color pink ]
  ]

  ;; Shielded Shared-policy Multi-Agent Double DQN.
  ;; Tất cả xe dùng chung Q_network nhưng mỗi xe có state/action/reward riêng.
  ;; Cho phép chọn Greedy trong UI/BehaviorSpace để làm baseline so sánh.
  if not member? driving-policy ["Double Deep Q-Network" "Greedy"] [
    set driving-policy "Double Deep Q-Network"
  ]

  ;; Cấu hình ổn định cho NetLogo + Python/TensorFlow.
  ;; Các cap này đồng bộ với slider để tránh hiểu nhầm khi chạy thực nghiệm.
  if batch-size < 32 [ set batch-size 32 ]
  if batch-size > 128 [ set batch-size 128 ]
  if memory-size < 5000 [ set memory-size 5000 ]
  if memory-size > 20000 [ set memory-size 20000 ]
  set dqn-train-interval 2
  ;; Warmup tăng lên để tránh train quá sớm khi replay memory chưa đủ đa dạng.
  set dqn-warmup-size max (list 512 (batch-size * 4))

  py:setup py:python
  (py:run
    "import os"
    "os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'"
    "import numpy as np")

  ;; Action space: 0=accelerate, 1=keep, 2=decelerate, 3=yield/wait.
  py:set "action_size" 4
  py:set "gamma" discount-factor
  py:set "alpha" learning-rate

  setup-approximate-algos
  init-marl-log

  ;; reset-ticks đã được gọi trước khi create-or-remove-cars để spawn-tick hợp lệ.
  reset-timer
end

to set-density-low
  set traffic-scenario "Low (4 cars)"
  set nb-cars-max 4
  set number-of-cars 4
end

to set-density-medium
  set traffic-scenario "Medium (6 cars)"
  set nb-cars-max 6
  set number-of-cars 6
end

to set-density-high
  set traffic-scenario "High (8 cars)"
  set nb-cars-max 8
  set number-of-cars 8
end

to apply-traffic-scenario
  ;; Dùng cho MT6: chạy nhiều kịch bản lưu lượng khác nhau.
  ;; NetLogo chooser traffic-scenario là đầu vào thực nghiệm, không phải controller.
  if not member? traffic-scenario ["Low (4 cars)" "Medium (6 cars)" "High (8 cars)"] [
    set traffic-scenario "High (8 cars)"
  ]
  if traffic-scenario = "Low (4 cars)" [
    set nb-cars-max 4
    set number-of-cars 4
    stop
  ]
  if traffic-scenario = "Medium (6 cars)" [
    set nb-cars-max 6
    set number-of-cars 6
    stop
  ]
  set nb-cars-max 8
  set number-of-cars 8
end

to-report desired-cars-for-origin [o]
  ;; Phân bổ cân bằng theo 4 hướng để tạo các kịch bản 4/6/8 xe.
  if nb-cars-max <= 4 [ report 1 ]
  if nb-cars-max = 6 [
    if member? o ["N" "S"] [ report 2 ]
    report 1
  ]
  report 2
end

to go
  if ticks >= simulation-steps [
    print timer
    stop
  ]

  if (driving-policy = "Double Deep Q-Network") and (marl-mode = "eval") and (not dqn-eval-ready?) [
    print "ERROR: Double DQN eval requires a trained checkpoint. Run train-dqn/save first or place checkpoints next to the model."
    stop
  ]

  if dynamic-situation? [
    if (random-float 1 <= prob-add-car) and (number-of-cars < nb-cars-max) [
      set number-of-cars (number-of-cars + 1)
    ]
  ]

  create-or-remove-cars
  ask cars [ perceive-self ]
  set nb-collisions 0

  ifelse driving-policy = "Greedy" [
    ask cars [ move-forward-greedy ]
  ][
    go-approximate-algos
  ]

  if driving-policy = "Greedy" [ handle-terminal-cars ]

  if any? cars [
    set total-reward total-reward + sum [reward] of cars
  ]
  if ticks > 0 [ set avg-reward total-reward / ticks ]
  update-marl-metrics
  if ticks mod marl-log-interval = 0 [ log-marl-metrics ]
  ;
  tick
end

to draw-road
  clear-patches
  clear-drawing
  set-default-shape cars "car-top"

  ask patches [
    set pcolor green + 2
    set patch-type "grass"
  ]

  ; Bản nền đã sửa:
  ; - vạch trắng crosswalk đủ 7 sọc, có sọc giữa, không bị hở
  ; - không có vạch nâu sau crosswalk về phía ngã tư
  ; - không có vạch nâu trong ô giao lộ
  ; - xe là agent NetLogo chạy phía trên
  ifelse file-exists? "assets/intersection_bg.png" [
    import-drawing "assets/intersection_bg.png"
  ] [
    user-message "Không tìm thấy assets/intersection_bg.png. Model dùng nền patch đơn giản."
  ]

  ; Lớp logic MARL4AV.
  ask patches with [ (abs pxcor <= road-half-width) or (abs pycor <= road-half-width) ] [
    set patch-type "road"
  ]

  ask patches with [ (abs pxcor <= conflict-half-width) and (abs pycor <= conflict-half-width) ] [
    set patch-type "conflict"
  ]

  ask patches with [pycor = stop-line-offset and abs pxcor <= road-half-width] [
    set patch-type "stopline"
  ]
  ask patches with [pycor = (- stop-line-offset) and abs pxcor <= road-half-width] [
    set patch-type "stopline"
  ]
  ask patches with [pxcor = stop-line-offset and abs pycor <= road-half-width] [
    set patch-type "stopline"
  ]
  ask patches with [pxcor = (- stop-line-offset) and abs pycor <= road-half-width] [
    set patch-type "stopline"
  ]

  set lanes (list (- lane-offset) lane-offset)
  set car-lanes lanes
  set car-lanes-left (list (- lane-offset))
  set car-lanes-right (list lane-offset)
end

to draw-road-lines
end

to draw-line [ y line-color gap ]
end

to create-or-remove-cars
  ;; Nếu còn xe đã ra khỏi thế giới thì xóa để sinh xe mới.
  ;; Không xóa collided? ở đây để tránh xe biến mất ngay khi chạm nhau.
  ask cars with [ leaving-world? ] [ die ]

  ;; Kịch bản lưu lượng lấy từ traffic-scenario / nb-cars-max:
  ;; Low=4 xe (1 mỗi hướng), Medium=6 xe (N/S nhiều hơn), High=8 xe (2 mỗi hướng).
  set number-of-cars nb-cars-max

  ;; Nếu nhiều hơn nhu cầu mỗi hướng thì giữ các xe gần giao lộ hơn và không kill xe đang trong conflict zone.
  foreach ["N" "S" "E" "W"] [ o ->
    let desired desired-cars-for-origin o
    let same-origin cars with [ origin = o ]
    if count same-origin > desired [
      let keepers [self] of min-n-of desired same-origin [ dist-to-center ]
      ask same-origin with [ not member? self keepers and not in-conflict-zone? ] [
        die
      ]
    ]
  ]

  ;; Nếu thiếu xe hướng nào thì sinh thêm cho đủ theo kịch bản hiện tại.
  foreach ["N" "S" "E" "W"] [ o ->
    let desired desired-cars-for-origin o
    let missing desired - count cars with [ origin = o ]
    if missing > 0 [
      repeat missing [
        if spawn-free? o [
          create-cars 1 [ initialize-car o ]
        ]
      ]
    ]
  ]
end

to-report free-car [ car-road-patches ]
  report one-of patches with [ patch-type = "road" ]
end

to initialize-car [o] ;; turtle procedure in create-cars context
  set size 2.1
  set shape "car-top"
  set origin o
  ;; Route theo phân bố heuristic phục vụ mô phỏng đô thị: phần lớn đi thẳng, còn lại rẽ phải/rẽ trái.
  ;; Đây là giả định nhu cầu sinh xe để tạo dữ liệu thực nghiệm, không phải bộ điều phối luồng.
  let route-r random-float 1
  ifelse route-r < 0.70 [
    set route "straight"
  ][
    ifelse route-r < 0.86 [ set route "right" ] [ set route "left" ]
  ]
  set target-lane 0
  set speed-top speed-max
  set speed 0.48 + random-float 0.16
  set patience (max-patience / 2) + random (max-patience / 2)
  set damaged-inlane-duration 0
  set damaged-inrescue-duration 0
  set reward 0
  set action 1
  set waited-steps 0
  set turn-done? false
  set collided? false
  set exit-bonus? false
  set spawn-tick ticks
  set entered-intersection-tick -1
  set prev-dist-to-stop 0
  set progress-to-stop 0
  set safety-brake? false
  set near-collision? false
  set local-yield? false
  set phase "approaching"

  ;; REALISTIC SPAWN FIX:
  ;; Xe mới luôn xuất hiện ở đầu đường/biên ngoài của mô phỏng, không xuất hiện ngay gần giao lộ.
  ;; Nếu đầu đường đang bị chiếm, spawn-free? sẽ không cho tạo xe mới ở tick đó.
  let spawn-margin 2.0

  if origin = "N" [
    setxy (- lane-offset) (max-pycor - spawn-margin)
    set heading 180
  ]
  if origin = "S" [
    setxy lane-offset (min-pycor + spawn-margin)
    set heading 0
  ]
  if origin = "E" [
    setxy (max-pxcor - spawn-margin) lane-offset
    set heading 270
  ]
  if origin = "W" [
    setxy (min-pxcor + spawn-margin) (- lane-offset)
    set heading 90
  ]

  set color get-car-default-color self
  perceive-self
end

to-report spawn-free? [o]
  let spawn-margin 2.0
  let sx 0
  let sy 0
  if o = "N" [ set sx (- lane-offset) set sy (max-pycor - spawn-margin) ]
  if o = "S" [ set sx lane-offset set sy (min-pycor + spawn-margin) ]
  if o = "E" [ set sx (max-pxcor - spawn-margin) set sy lane-offset ]
  if o = "W" [ set sx (min-pxcor + spawn-margin) set sy (- lane-offset) ]

  ;; Không cho xe mới sinh ra nếu đầu đường còn xe khác quá gần.
  ;; Điều này tạo luồng xe từ ngoài vào thật hơn thay vì tự nhiên xuất hiện ngay gần giao lộ.
  report not any? cars with [origin = o and distancexy sx sy < 8.0]
end

;;==============================================================
;; PHẦN 3 — THUẬT TOÁN DOUBLE DQN
;; khởi tạo Python/TensorFlow, chọn hành động, training loop
;;==============================================================

to setup-approximate-algos
  ;; Final clean configuration: fixed 11-dimensional state, matching Chapter 3.
  ;; Do not append epsilon or time to the state; train a fresh 11D checkpoint.
  ;; Pure shared-policy MARL state với DOUBLE DQN.
  ;; Kiến trúc gồm 2 mạng:
  ;;   Q_network     (online network): vừa chọn action, vừa được train mỗi bước.
  ;;   Q_hat_network (target network): chỉ đánh giá Q-value, cập nhật định kỳ (hard copy).
  ;; Double DQN: action chọn bởi Q_network, giá trị tính bởi Q_hat_network → giảm overestimation.
  ;; Không đưa quyền ưu tiên/reservation vào state. Agent chỉ quan sát cục bộ:
  ;; tốc độ, khoảng cách tới stop-line, xe trước, xe cắt ngang, vùng conflict,
  ;; nguy cơ xung đột, ý định route, phase và thời gian chờ.
  set state-env (list
    [-> speed]
    [-> dist-stop-normalized]
    [-> front-gap-normalized]
    [-> front-relative-speed-normalized]
    [-> left-gap-normalized]
    [-> right-gap-normalized]
    [-> bool-to-int center-occupied?]
    [-> cross-risk-normalized]
    [-> route-code / 2]
    [-> phase-code / 3]
    [-> wait-normalized])


  py:set "input_state_size" length state-env
  py:set "hidden_layer_size" hidden-layer-size
  py:set "memory_size" memory-size
  py:set "batch_size" batch-size
  py:set "train_interval" dqn-train-interval
  py:set "warmup_size" dqn-warmup-size
  py:set "ac_update_steps" ac-update-steps

  (py:run
    "import tensorflow as tf"
    "from tensorflow import keras"
    "from keras import layers"
    "tf.keras.backend.clear_session()"
    "optimizer = keras.optimizers.Adam(learning_rate=alpha, clipnorm=1.0)"
    "# --- DOUBLE DQN: Hai mang rieng biet ---"
    "# Q_network (online): chon action tot nhat tai s_prime, duoc cap nhat moi train_interval buoc."
    "# Q_hat_network (target): danh gia Q-value tai action da chon, cap nhat cham moi update_steps."
    "Q_network = keras.Sequential(["
    "    keras.Input(shape=(input_state_size,)),"
    "    layers.Dense(hidden_layer_size, activation='relu'),"
    "    layers.Dense(hidden_layer_size, activation='relu'),"
    "    layers.Dense(action_size, bias_initializer=keras.initializers.Constant([0.80, 0.40, -0.20, -1.00]))"
    "])"
    "Q_network.compile(optimizer=optimizer, loss=keras.losses.Huber())"
    "Q_hat_network = keras.models.clone_model(Q_network)"
    "Q_hat_network.set_weights(Q_network.get_weights())"
    "memory = []"
    "step = 0"
    "update_steps = int(ac_update_steps)"

    "@tf.function(reduce_retracing=True)"
    "def predict_q(states_tensor):"
    "    return Q_network(states_tensor, training=False)"
    "@tf.function(reduce_retracing=True)"
    "def train_step(s_b, t_b):"
    "    with tf.GradientTape() as tape:"
    "        q_pred = Q_network(s_b, training=True)"
    "        loss = tf.reduce_mean(tf.keras.losses.huber(t_b, q_pred))"
    "    grads = tape.gradient(loss, Q_network.trainable_variables)"
    "    optimizer.apply_gradients(zip(grads, Q_network.trainable_variables))")
end

to go-approximate-algos
  ;; Shielded Shared-policy Multi-Agent DOUBLE DQN:
  ;; - Mỗi xe quan sát state cục bộ riêng.
  ;; - Tất cả xe dùng chung Q_network (online) để chọn action theo ε-greedy.
  ;; - Replay memory gom kinh nghiệm của mọi xe: (s, a, r, s', done).
  ;; - Training: Q_network chọn action tại s', Q_hat_network đánh giá giá trị → Double DQN.

  ask cars [
    perceive-self
    set state map runresult state-env
  ]

  let car-list sort cars
  if empty? car-list [ stop ]
  py:set "states" map [ t -> [ state ] of t ] car-list

  ;; Double DQN action selection: Q_network (online) chọn greedy action.
  ;; Không action mask, không sửa action sau khi network chọn.
  ;; Agent được phép chọn sai; reward sẽ phạt các hành vi nguy hiểm/không hiệu quả.
  let greedy-actions py:runresult "np.argmax(predict_q(np.array(states, dtype=np.float32)).numpy(), axis=1).tolist()"

  (foreach car-list greedy-actions [ [t a] ->
    ask t [
      ifelse random-float 1 < get-epsilon [
        set action exploration-action
      ][
        set action a
      ]
    ]
  ])

  ask cars [
    move-forward-rl
    set next-state map runresult state-env
  ]

  ;; done=true chỉ khi xe hoàn thành lộ trình/rời thế giới.
  ;; Va chạm là reward âm rất lớn nhưng không xóa xe ngay để tránh hiện tượng xe biến mất tại giao lộ.
  let data [ (list state action reward next-state (exit-bonus? or leaving-world?)) ] of cars

  if marl-mode = "train" [
    py:set "new_experience" data
    (py:run
      "memory.extend(new_experience)"
      "memory_size_int = int(memory_size)"
      "batch_size_int = int(batch_size)"
      "if len(memory) > memory_size_int:"
      "    memory = memory[-memory_size_int:]"
      "step = step + 1"
      "if len(memory) >= int(warmup_size) and (step % int(train_interval) == 0):"
      "    sample_size = max(1, min(batch_size_int, len(memory)))"
      "    rewards_all = np.array([abs(float(m[2])) for m in memory], dtype=np.float32)"
      "    dones_all = np.array([(len(m) >= 5 and bool(m[4])) for m in memory], dtype=np.float32)"
      "    priorities = rewards_all + 0.20 * dones_all + 0.05"
      "    priorities = priorities / priorities.sum()"
      "    sample_ix = np.random.choice(len(memory), size=sample_size, replace=True, p=priorities)"
      "    states_b = np.array([memory[i][0] for i in sample_ix], dtype=np.float32)"
      "    actions_b = np.array([memory[i][1] for i in sample_ix], dtype=np.int64)"
      "    rewards_b = np.array([memory[i][2] for i in sample_ix], dtype=np.float32)"
      "    next_states_b = np.array([memory[i][3] for i in sample_ix], dtype=np.float32)"
      "    dones_b = np.array([(len(memory[i]) >= 5 and bool(memory[i][4])) for i in sample_ix], dtype=bool)"
      "    targets = predict_q(states_b).numpy().copy()"
      "    # === DOUBLE DQN TARGET COMPUTATION ==="
      "    # Buoc 1 (CHON action): dung Q_network (online) de chon action tot nhat tai s_prime"
      "    # a_star = argmax_a Q_network(s_prime, a)"
      "    next_actions = np.argmax(predict_q(next_states_b).numpy(), axis=1)"
      "    # Buoc 2 (DANH GIA gia tri): dung Q_hat_network (target) de tinh Q(s_prime, a_star)"
      "    # Q_target(s_prime, a_star): tach biet chon action va danh gia, giam overestimation bias"
      "    q_next_target = Q_hat_network(next_states_b, training=False).numpy()"
      "    q_values = q_next_target[np.arange(sample_size), next_actions]"
      "    # Neu la trang thai terminal (done=True): Q(s_prime, a_star) = 0 (khong co future reward)"
      "    q_values[dones_b] = 0.0"
      "    # Buoc 3 (CAP NHAT target): y = r + gamma * Q_hat(s_prime, a_star)"
      "    targets[np.arange(targets.shape[0]), actions_b] = rewards_b + gamma * q_values"
      "    train_step(states_b, targets)"
      "# Cap nhat Q_hat_network (hard copy) theo dinh ky update_steps"
      "if step % int(update_steps) == 0:"
      "    Q_hat_network.set_weights(Q_network.get_weights())")
  ]

  set dqn-memory-count py:runresult "len(memory)"

  ;; Sau khi đã lưu transition, chỉ xóa xe đã qua khỏi môi trường.
  ;; Xe va chạm KHÔNG bị xóa tại giao lộ; nó được phạt và tách nhẹ bằng local safety.
  let terminal-cars cars with [exit-bonus? or leaving-world?]
  if any? terminal-cars [
    let successful terminal-cars with [exit-bonus? or leaving-world?]
    if any? successful [
      ;; Passage-time metrics cho báo cáo: từ lúc spawn tới lúc thoát, và từ lúc vào nút tới lúc thoát.
      set completed-trips completed-trips + count successful
      set total-transit-time total-transit-time + sum [ticks - spawn-tick] of successful
      set total-wait-time total-wait-time + sum [waited-steps] of successful
      let cleared successful with [entered-intersection-tick >= 0]
      if any? cleared [
        set completed-clearance-trips completed-clearance-trips + count cleared
        set total-clearance-time total-clearance-time + sum [ticks - entered-intersection-tick] of cleared
      ]

      set total-successes total-successes + count successful
      if marl-mode = "eval" [
        set eval-success-N eval-success-N + count successful with [origin = "N"]
        set eval-success-S eval-success-S + count successful with [origin = "S"]
        set eval-success-E eval-success-E + count successful with [origin = "E"]
        set eval-success-W eval-success-W + count successful with [origin = "W"]
      ]
    ]
    if marl-mode = "eval" [
      set eval-collision-N eval-collision-N + count terminal-cars with [collided? and origin = "N"]
      set eval-collision-S eval-collision-S + count terminal-cars with [collided? and origin = "S"]
      set eval-collision-E eval-collision-E + count terminal-cars with [collided? and origin = "E"]
      set eval-collision-W eval-collision-W + count terminal-cars with [collided? and origin = "W"]
    ]
    ask terminal-cars [ die ]
  ]
end

to handle-terminal-cars
  ;; Dùng cho Greedy baseline và các loop không lưu replay memory.
  let terminal-cars cars with [exit-bonus? or leaving-world?]
  if any? terminal-cars [
    let successful terminal-cars with [exit-bonus? or leaving-world?]
    if any? successful [
      set completed-trips completed-trips + count successful
      set total-transit-time total-transit-time + sum [ticks - spawn-tick] of successful
      set total-wait-time total-wait-time + sum [waited-steps] of successful
      let cleared successful with [entered-intersection-tick >= 0]
      if any? cleared [
        set completed-clearance-trips completed-clearance-trips + count cleared
        set total-clearance-time total-clearance-time + sum [ticks - entered-intersection-tick] of cleared
      ]
      set total-successes total-successes + count successful
      if marl-mode = "eval" [
        set eval-success-N eval-success-N + count successful with [origin = "N"]
        set eval-success-S eval-success-S + count successful with [origin = "S"]
        set eval-success-E eval-success-E + count successful with [origin = "E"]
        set eval-success-W eval-success-W + count successful with [origin = "W"]
      ]
    ]
    ask terminal-cars [ die ]
  ]
end














;;==============================================================
;; PHẦN 4 — DI CHUYỂN & SHIELD
;; thực thi hành động, reward, bộ lọc an toàn
;;==============================================================

to move-forward-greedy  ;; car procedure
  perceive-self

  ifelse should-yield? [
    ifelse dist-to-stop <= 1.2 [ set action 3 ] [ set action 2 ]
  ][
    ifelse speed < (min (list speed-top 0.45)) [ set action 0 ] [ set action 1 ]
  ]

  move-forward-rl
end

to move-forward-rl ;; car procedure
  set collided? false
  set exit-bonus? false
  set safety-brake? false
  set near-collision? false
  set local-yield? false

  ;; Quan sát tại thời điểm s_t.
  perceive-self
  set prev-dist-to-stop dist-to-stop

  ;; Action semantics learned by Double DQN:
  ;; 0 = accelerate, 1 = keep, 2 = decelerate, 3 = yield/wait.
  ;; Không có rule-based coordinator và không override action.
  if action = 0 [ speed-up-car ]
  if action = 1 [ ]
  if action = 2 [ slow-down-car ]
  if action = 3 [
    slow-down-car
    if speed > 0.05 [ set speed speed - deceleration ]
    if speed < 0 [ set speed 0 ]
  ]

  ;; Chỉ giữ ràng buộc vật lý của xe: tốc độ không âm và không vượt speed-top.
  if speed > speed-top [ set speed speed-top ]
  if speed < speed-min [ set speed speed-min ]

;; SHIELD thực sự — chỉ tắt những gì liên quan đến PHÒNG VA CHẠM
  if shield-enabled? [ apply-local-ttc-yield-filter    ]
  if shield-enabled? [ apply-conflict-entry-shield     ]
  apply-local-creep-filter          ; ← LUÔN BẬT — giúp xe di chuyển vật lý
  apply-clearance-speed-filter      ; ← LUÔN BẬT — giúp xe thoát conflict zone
  apply-local-safety-filter         ; ← LUÔN BẬT — ràng buộc vật lý
  if shield-enabled? [ apply-conflict-lock-resolution  ]

  if safety-brake? [ set total-shield-interventions total-shield-interventions + 1 ]

  fd speed * speed-ratio
  maybe-turn
  enforce-physical-spacing

  ;; Quan sát lại tại s_{t+1}. Đây là lỗi quan trọng đã sửa:
  ;; bản trước tính reward/next-state bằng dist/front/side gap cũ trước khi xe di chuyển,
  ;; làm agent không học được progress và dễ đứng im.
  set dist-to-stop get-dist-to-stop-line
  set dist-to-center distancexy 0 0
  set front-gap get-front-gap
  set left-gap get-side-gap left-origin-of origin
  set right-gap get-side-gap right-origin-of origin
  set center-occupied? any? other cars with [in-conflict-zone?]
  set has-priority? (not center-occupied?)
  set progress-to-stop prev-dist-to-stop - dist-to-stop

  update-phase
  detect-collisions
  update-patience

  ;; Không die ngay tại đây. Cần lưu terminal transition vào replay memory trước.
  if leaving-world? [ set exit-bonus? true ]
  set reward get-reward
end

to-report get-reward
  ;; Reward-driven autonomous intersection navigation.
  ;; Không reservation, không priority cứng, không action override.
  ;; Mục tiêu học: an toàn + tiến về giao lộ + qua giao lộ + giảm chờ.
  if collided? [ report -260 ]

  let r -0.04  ;; time penalty để tránh đứng mãi.
  let safe-front? front-gap >= (1.2 + speed * 2.8)

  ;; Movement prior bằng reward, không phải bộ điều phối:
  ;; agent vẫn tự chọn action, nhưng đứng yên khi không có nguy cơ sẽ bị phạt.
  set r r + (0.65 * speed)
  if (speed <= 0.04) and not ((dist-to-stop <= 2.4) and (center-occupied? or cross-risk-normalized > 0.65)) [
    set r r - 8.0
  ]
  if (speed <= 0.04) and (dist-to-stop > 2.8) [ set r r - 25.0 ]
  let cross-risk cross-risk-normalized

  ;; Potential-based progress shaping: nếu xe tiến gần stop-line thì thưởng,
  ;; nếu không tiến hoặc đứng xa giao lộ thì bị phạt. Đây là reward học, không ép action.
  if phase = "approaching" [
    if progress-to-stop > 0 [ set r r + min (list 3.0 (7.0 * progress-to-stop)) ]
    if progress-to-stop <= 0 and dist-to-stop > 2.4 [ set r r - 3.5 ]
    if speed <= 0.04 and dist-to-stop > 2.4 [ set r r - 7.0 ]
  ]

  ;; Action shaping rất nhẹ. Không dùng để điều khiển thay agent.
  if action = 0 [ set r r + 0.02 ]
  if action = 1 [ set r r + 0.01 ]
  if action = 2 [ set r r - 0.01 ]
  if action = 3 [ set r r - 0.04 ]

  ;; Phạt yield/wait vô ích khi còn xa giao lộ và không có rủi ro.
  ;; Đây là tín hiệu học để tránh policy đứng yên, không phải override.
  if (action = 3) and (dist-to-stop > 2.6) and safe-front? and (cross-risk < 0.45) [ set r r - 20.0 ]
  if (action = 2) and (dist-to-stop > 2.6) and safe-front? and (cross-risk < 0.45) and (speed < 0.14) [ set r r - 4.0 ]

  ;; Safety shaping dựa trên quan sát cục bộ.
  if not safe-front? [ set r r - 10 ]
  if front-relative-speed-normalized > 0.35 and front-gap < 4 [ set r r - 6 ]

  ;; Conflict-zone risk: agent tự học rằng tăng tốc vào giao lộ khi có rủi ro là xấu.
  if (dist-to-stop <= 2.4) and (cross-risk > 0.68) and (action = 0) [ set r r - 18 ]
  if (dist-to-stop <= 2) and center-occupied? and (action = 0 or action = 1) [ set r r - 14 ]

  ;; Yield/wait chỉ được thưởng khi có rủi ro giao cắt thật sự gần stop-line.
  if (action = 3) and (dist-to-stop <= 2.2) and (cross-risk > 0.68 or center-occupied?) [ set r r + 1.0 ]
  if (action = 3) and safe-front? and (cross-risk < 0.25) and (not center-occupied?) [ set r r - 1.2 ]

  ;; Phạt chờ lâu theo mọi hướng như nhau để tránh starvation nhưng không cấp quyền ưu tiên cứng.
  if phase = "waiting" [ set r r - min (list 8 (0.08 * waited-steps)) ]

  ;; Phạt khi phải kích hoạt lớp an toàn cục bộ. Điều này dạy agent tự giảm tốc/yield sớm hơn,
  ;; thay vì phụ thuộc vào bộ lọc vật lý.
  ;; Thưởng nhẹ nếu agent nhường cục bộ đúng lúc theo TTC ở trước yield line.
  ;; Nếu xe nhường khi nguy cơ giao cắt cao, đây là hành vi mong muốn.
  if local-yield? [ ifelse dist-to-stop <= 2.2 [ set r r + 1.0 ] [ set r r - 2.5 ] ]

  ;; Không muốn xe dừng trên zebra/crosswalk hoặc trong vùng giao cắt.
  ;; Nếu đã vượt yield line mà đứng lại thì bị phạt để học hành vi clear-intersection.
  if (dist-to-stop <= 0.20) and (not passed-intersection?) and (speed <= 0.08) [ set r r - 18 ]
  if in-conflict-zone? and speed <= 0.12 [ set r r - 18 ]
  if in-conflict-zone? and speed > 0.25 [ set r r + 10.0 ]
  if phase = "exiting" and speed > 0.25 [ set r r + 5.0 ]

  if safety-brake? [ set r r - 10 ]
  if near-collision? [ set r r - 8 ]

  ;; Hoàn thành nhiệm vụ.
  if phase = "crossing" [ set r r + 2.0 ]
  if phase = "exiting" [ set r r + 4.0 ]
  if (exit-bonus? or leaving-world?) [ set r r + 95 ]

  report r
end





to slow-down-car ;; car procedure
  set speed speed - deceleration
  if speed < 0 [ set speed 0 ]
end

to speed-up-car ;; car procedure
  set speed speed + acceleration
  if speed > speed-top [ set speed speed-top ]
end

to apply-local-ttc-yield-filter ;; car procedure
  ;; Local TTC yielding, không có bộ điều phối trung tâm.
  ;; Mỗi xe tự ước lượng thời gian tới vùng xung đột từ quan sát cục bộ.

  if passed-intersection? [ stop ]
  if in-conflict-zone? [ stop ]
  if dist-to-stop <= 0.20 [ stop ]   ;; đã vượt yield line thì không dừng trên crosswalk
  if dist-to-stop > 2.8 [ stop ]

  let me self
  let my-ttc time-to-conflict
  ;; Xe chờ lâu được giảm điểm TTC để tránh starvation, nhưng không ưu tiên hướng nào.
  let my-score my-ttc - min (list 1.4 (waited-steps * 0.035))

  let conflict-cars other cars with [
    approaching-conflict?
    and perpendicular-heading? heading [heading] of me
    and distancexy 0 0 < 6.4
  ]
  if not any? conflict-cars [ stop ]

  let earlier-cars conflict-cars with [
    ((time-to-conflict - min (list 1.4 (waited-steps * 0.035))) < (my-score - 0.75))
    or ((abs ((time-to-conflict - min (list 1.4 (waited-steps * 0.035))) - my-score) <= 0.25) and (who < [who] of me))
  ]

  if any? earlier-cars [
    set local-yield? true
    set safety-brake? true
    set near-collision? true
    ;; Nhường bằng giảm tốc trước vạch, không bò lên crosswalk rồi dừng.
    ifelse dist-to-stop <= 0.65 [
      set speed 0
    ][
      set speed max (list 0.18 (speed - deceleration * 0.85))
    ]
  ]
end

to-report approaching-conflict? ;; car procedure
  if passed-intersection? [ report false ]
  if in-conflict-zone? [ report true ]
  report dist-to-stop <= 2.2
end

to-report time-to-conflict ;; car procedure
  ;; Ước lượng thời gian còn lại để tới stop-line/conflict zone.
  ;; Dùng speed nhỏ nhất để tránh chia cho 0.
  let v max (list 0.05 speed)
  report max (list 0 (dist-to-stop / v))
end

to-report perpendicular-heading? [h1 h2]
  let d abs (h1 - h2)
  if d > 180 [ set d 360 - d ]
  report d = 90
end

to apply-conflict-entry-shield ;; car procedure
  ;; Shield cục bộ chống va chạm tại miệng giao lộ.
  ;; Mục tiêu: sửa đúng lỗi xe va chạm trong conflict zone của bản NO_CROSSWALK_STOP,
  ;; nhưng KHÔNG khóa xe từ xa như các bản shield quá bảo thủ trước đó.
  ;;
  ;; Nguyên tắc:
  ;; - Xe đã ở trong conflict zone thì không bị chặn, để nó thoát giao lộ.
  ;; - Xe còn xa yield line thì không bị chặn.
  ;; - Chỉ khi xe sắp bước vào conflict zone/yield line và có xe cắt ngang đang chiếm vùng xung đột,
  ;;   xe mới dừng tại yield line trước crosswalk.

  if passed-intersection? [ stop ]
  if in-conflict-zone? [ stop ]
  if speed <= 0 [ stop ]
  if dist-to-stop > 1.60 [ stop ]

  let me self
  let nx next-x-at-speed speed
  let ny next-y-at-speed speed

  let will-enter-conflict? ((abs nx <= conflict-half-width + 0.25) and (abs ny <= conflict-half-width + 0.25))
  let at-yield-line? dist-to-stop <= 0.55

  if not (will-enter-conflict? or at-yield-line?) [ stop ]

  let blocking-cross-traffic other cars with [
    not passed-intersection?
    and perpendicular-heading? heading [heading] of me
    and (
      in-conflict-zone?
      or phase = "crossing"
      or ((abs xcor <= conflict-half-width + 0.65) and (abs ycor <= conflict-half-width + 0.65))
    )
  ]

  if any? blocking-cross-traffic [
    set speed 0
    set safety-brake? true
    set local-yield? true
    set near-collision? true
    stop
  ]

  ;; Nếu điểm dự phóng nằm quá gần xe khác ở ngay miệng giao lộ thì cũng dừng.
  ;; Ngưỡng nhỏ để tránh gây deadlock; car-following ở apply-local-safety-filter xử lý phần cùng làn.
  if any? other cars with [distancexy nx ny < 2.15 and distancexy 0 0 < 4.0] [
    set speed 0
    set safety-brake? true
    set near-collision? true
  ]
end

to apply-local-creep-filter ;; car procedure
  ;; Local anti-deadlock/progress behavior cho giao lộ không đèn.
  ;; Nếu xe đang đứng lâu và không có xe ngay phía trước, xe nhích rất chậm để tạo dữ liệu học và phá kẹt.
  ;; Đây không phải bộ điều phối: mỗi xe tự quyết định dựa trên quan sát cục bộ của chính nó.
  if safety-brake? [ stop ]
  if local-yield? [ stop ]
  if passed-intersection? [ stop ]
  if front-gap < 3.4 [ stop ]

  ;; Xa giao lộ: không đứng im vô lý.
  if (dist-to-stop > 2.6) and speed < 0.24 [
    set speed 0.24
    stop
  ]

  ;; Gần yield line: nếu đã chờ quá lâu, nhích nhẹ nhưng safety filter vẫn có quyền chặn nếu sắp chồng xe.
  if (dist-to-stop <= 2.4) and (waited-steps > 35) and speed < 0.16 [
    set speed 0.16
  ]
end

to apply-clearance-speed-filter ;; car procedure
  ;; Local clearance behavior for realistic intersection discharge.
  ;; The Double DQN still chooses the action. This filter only prevents an already-committed
  ;; vehicle from crawling or stopping on crosswalk/conflict patches when no immediate
  ;; physical overlap is predicted.
  let committed? false
  if in-conflict-zone? [ set committed? true ]
  if (dist-to-stop <= 0.20) and (not passed-intersection?) [ set committed? true ]
  if phase = "crossing" [ set committed? true ]
  if phase = "exiting" [ set committed? true ]

  if committed? and (not safety-brake?) and (not local-yield?) [
    ;; If a vehicle is already committed, clear the intersection at a practical speed.
    ;; Lower than speed-top so it still looks smooth, but high enough to avoid unrealistic crawling.
    if speed < 0.44 [ set speed min (list speed-top 0.44) ]
  ]

  ;; Once the car has passed the conflict zone, speed up smoothly to normal cruise speed.
  if passed-intersection? and (not safety-brake?) and (not local-yield?) [
    if speed < 0.62 [ set speed min (list speed-top (speed + acceleration * 2.0)) ]
  ]
end

to apply-local-safety-filter ;; car procedure
  ;; Local physical safety. Không cấp quyền đi trước cho hướng nào; chỉ bảo đảm khoảng cách xe.
  ;; Mục tiêu: không chồng xe, không bám đuôi quá sát, nhưng cũng không khóa cứng toàn bộ giao lộ.

  ;; 1) Car-following theo xe phía trước cùng làn/cùng heading.
  let ahead get-car-ahead
  if ahead != nobody [
    let gap distance ahead
    let desired-gap (4.2 + speed * 3.0)
    if gap < desired-gap [
      set near-collision? true
      set safety-brake? true
      let allowed-speed max (list 0 ((gap - 3.20) / speed-ratio * 0.45))
      set speed min (list speed allowed-speed)
      if gap < 3.35 [ set speed 0 ]
      if speed < 0.03 [ set speed 0 ]
    ]
  ]

  ;; 2) Kiểm tra vị trí dự phóng. Ngưỡng vừa đủ để tránh chồng hình,
  ;; nhưng không quá lớn để gây deadlock khi các xe đang trong vùng giao cắt.
  let nx next-x-at-speed speed
  let ny next-y-at-speed speed
  let projected-threshold 2.05
  if in-conflict-zone? [ set projected-threshold 1.75 ]
  if passed-intersection? [ set projected-threshold 1.90 ]

  if any? other cars with [distancexy nx ny < projected-threshold] [
    set near-collision? true
    set safety-brake? true
    set speed 0
  ]
end

to-report next-x-at-speed [sp] ;; car procedure
  let step sp * speed-ratio
  if heading = 90  [ report xcor + step ]
  if heading = 270 [ report xcor - step ]
  report xcor
end

to-report next-y-at-speed [sp] ;; car procedure
  let step sp * speed-ratio
  if heading = 0   [ report ycor + step ]
  if heading = 180 [ report ycor - step ]
  report ycor
end

to apply-conflict-lock-resolution ;; car procedure
  ;; Xử lý đúng lỗi: hai xe từ hai hướng vuông góc dính nhau trong conflict zone rồi cùng đứng.
  ;; Không dùng bk, không teleport xe, không ưu tiên hướng Bắc/Nam/Đông/Tây.
  ;; Nguyên tắc cục bộ:
  ;; - Nếu mình chưa vào conflict zone mà có xe vuông góc đang ở conflict zone rất gần -> dừng lại.
  ;; - Nếu cả hai đã vào conflict zone và quá gần nhau -> xe gần lối thoát hơn được tiếp tục đi,
  ;;   xe còn lại dừng. Nhờ đó không còn cảnh cả hai cùng kẹt ở giữa giao lộ.

  if passed-intersection? [ stop ]

  let me self

  ;; 1) Xe chưa vào giao lộ phải nhường xe vuông góc đã ở trong giao lộ.
  if not in-conflict-zone? [
    let cross-inside other cars with [
      in-conflict-zone?
      and perpendicular-heading? heading [heading] of me
      and distance myself < 4.2
    ]
    if any? cross-inside [
      set speed 0
      set safety-brake? true
      set local-yield? true
      set near-collision? true
      stop
    ]
  ]

  ;; 2) Nếu mình đang trong giao lộ và có xe vuông góc rất gần,
  ;;    giải phóng deadlock bằng luật cục bộ "gần lối thoát hơn thì đi trước".
  if in-conflict-zone? [
    let cross-near other cars with [
      not passed-intersection?
      and perpendicular-heading? heading [heading] of me
      and distance myself < 3.1
    ]

    if any? cross-near [
      let my-exit-distance conflict-exit-distance
      let closest-cross min-one-of cross-near [conflict-exit-distance]
      let their-exit-distance [conflict-exit-distance] of closest-cross

      ;; Nếu mình ở gần lối thoát hơn, tiếp tục thoát giao lộ với tốc độ nhỏ nhưng đủ rõ.
      ;; Nếu ngang nhau thì dùng who để phá thế hòa, tránh cả hai cùng đứng.
      ifelse (my-exit-distance < their-exit-distance - 0.20)
          or ((abs (my-exit-distance - their-exit-distance) <= 0.20) and (who < [who] of closest-cross)) [
        set safety-brake? false
        set local-yield? false
        if speed < 0.34 [ set speed min (list speed-top 0.34) ]
      ][
        set speed 0
        set safety-brake? true
        set local-yield? true
        set near-collision? true
      ]
    ]
  ]
end

to-report conflict-exit-distance ;; car procedure
  ;; Khoảng cách còn lại để thoát khỏi conflict zone theo hướng hiện tại.
  ;; Giá trị càng nhỏ nghĩa là xe càng nên được giải phóng trước.
  if heading = 90  [ report max (list 0 (conflict-half-width - xcor)) ]
  if heading = 270 [ report max (list 0 (xcor + conflict-half-width)) ]
  if heading = 0   [ report max (list 0 (conflict-half-width - ycor)) ]
  if heading = 180 [ report max (list 0 (ycor + conflict-half-width)) ]
  report 999
end

;;==============================================================
;; PHẦN 5 — QUAN SÁT & TRẠNG THÁI
;; perception, state vector, va chạm, tiện ích hình học
;;==============================================================

to perceive-self ;; car procedure
  set dist-to-stop get-dist-to-stop-line
  set dist-to-center distancexy 0 0
  set front-gap get-front-gap
  set left-gap get-side-gap left-origin-of origin
  set right-gap get-side-gap right-origin-of origin
  set center-occupied? any? other cars with [in-conflict-zone?]
  ;; Không dùng priority cứng cho policy; biến này chỉ giữ để tương thích giao diện/các procedure cũ.
  set has-priority? (not center-occupied?)
  update-phase
end

to update-phase ;; car procedure
  if in-conflict-zone? [
    if entered-intersection-tick < 0 [ set entered-intersection-tick ticks ]
    set phase "crossing"
    stop
  ]
  if leaving-world? [
    set phase "exiting"
    stop
  ]
  ;; waiting only means the vehicle is waiting at the logical yield line BEFORE the crosswalk.
  if (dist-to-stop <= 1.25) and (not in-conflict-zone?) and (not passed-intersection?) and (speed <= 0.05) [
    set phase "waiting"
    stop
  ]
  if passed-intersection? [
    set phase "exiting"
    stop
  ]
  set phase "approaching"
end

to update-patience ;; car procedure
  ifelse (speed <= 0.05) and (not in-conflict-zone?) and (not passed-intersection?) and (dist-to-stop <= reservation-window + 1) [
    set patience max (list 0 (patience - 1))
    set waited-steps waited-steps + 1
  ] [
    set patience min (list max-patience (patience + 1))
  ]
end

to update-reservation
  ;; Pure MARL version: không dùng reservation hoặc bộ điều phối trung tâm.
  ;; Biến reserved-car-id chỉ giữ để không phá giao diện/procedure cũ.
  set reserved-car-id -1
end

to-report reservation-score ;; car procedure
  report 0
end

to-report axis-of-origin [o]
  if member? o ["N" "S"] [ report "NS" ]
  report "EW"
end











to-report dist-stop-normalized ;; car procedure
  report min (list 1 (dist-to-stop / (world-width / 2)))
end

to-report front-gap-normalized ;; car procedure
  report min (list 1 (front-gap / observation-max))
end

to-report left-gap-normalized ;; car procedure
  report min (list 1 (left-gap / observation-max))
end

to-report right-gap-normalized ;; car procedure
  report min (list 1 (right-gap / observation-max))
end

to-report front-relative-speed-normalized ;; car procedure
  let ahead-car get-car-ahead
  if ahead-car = nobody [ report 0 ]
  let rel-speed speed - [speed] of ahead-car
  report max (list 0 (min (list 1 (rel-speed / max (list 0.001 speed-max)))))
end

to-report cross-risk-normalized ;; car procedure
  ;; Rủi ro giao cắt cục bộ, dùng làm input/reward chứ không phải luật điều phối.
  let cross-gap min (list left-gap right-gap)
  let gap-risk max (list 0 (1 - (cross-gap / observation-max)))
  let stop-risk max (list 0 (1 - (dist-to-stop / 4.2)))
  let occupied-risk ifelse-value center-occupied? [1] [0]
  if in-conflict-zone? [ report 1 ]
  report min (list 1 ((0.45 * gap-risk) + (0.35 * stop-risk) + (0.20 * occupied-risk)))
end

to-report wait-normalized ;; car procedure
  report min (list 1 (waited-steps / max (list 1 max-patience)))
end

to-report route-code ;; car procedure
  if route = "left" [ report 0 ]
  if route = "straight" [ report 1 ]
  report 2
end

to-report phase-code ;; car procedure
  if phase = "approaching" [ report 0 ]
  if phase = "waiting" [ report 1 ]
  if phase = "crossing" [ report 2 ]
  report 3
end

to-report bool-to-int [b]
  ifelse b [ report 1 ] [ report 0 ]
end

to detect-collisions ;; car procedure
  let hit-cars other cars with [distance myself < collision-distance]
  if any? hit-cars [
    set collided? true
    set near-collision? true
    set safety-brake? true
    set speed 0

    ;; FIX V2: đếm collision theo cặp duy nhất (unique pair), tránh phụ thuộc vào cụm 2/3 xe.
    ;; Một cặp A-B chỉ được tính khi who của xe hiện tại nhỏ hơn who của xe còn lại.
    let counted-hit-cars hit-cars with [[who] of myself < who]
    if any? counted-hit-cars [
      set nb-collisions nb-collisions + count counted-hit-cars
      set total-collisions total-collisions + count counted-hit-cars
    ]

    ;; Không dùng bk để tách xe, vì bk làm xe chạy ngược khỏi giao lộ.
    ;; Collision được phạt nặng bằng reward; xe chỉ dừng lại để tránh tiếp tục chồng hình.
    ask hit-cars [
      set collided? true
      set near-collision? true
      set safety-brake? true
      set speed 0
    ]
  ]
end

to maybe-turn ;; car procedure
  if turn-done? [ stop ]
  if not in-conflict-zone? [ stop ]

  ; Rẽ theo làn bên phải. Trước khi snap sang làn mới, kiểm tra vị trí mục tiêu
  ; để tránh 2 xe chồng lên nhau sau khi rẽ.
  if origin = "N" [
    if route = "left"  and ycor <= 0.3 [
      ifelse turn-target-free? xcor (- lane-offset) [
        set ycor (- lane-offset) set heading 90 set turn-done? true
      ][ set speed 0 set safety-brake? true set near-collision? true ]
      stop
    ]
    if route = "right" and ycor <= 0.3 [
      ifelse turn-target-free? xcor lane-offset [
        set ycor lane-offset set heading 270 set turn-done? true
      ][ set speed 0 set safety-brake? true set near-collision? true ]
      stop
    ]
  ]
  if origin = "S" [
    if route = "left"  and ycor >= -0.3 [
      ifelse turn-target-free? xcor lane-offset [
        set ycor lane-offset set heading 270 set turn-done? true
      ][ set speed 0 set safety-brake? true set near-collision? true ]
      stop
    ]
    if route = "right" and ycor >= -0.3 [
      ifelse turn-target-free? xcor (- lane-offset) [
        set ycor (- lane-offset) set heading 90 set turn-done? true
      ][ set speed 0 set safety-brake? true set near-collision? true ]
      stop
    ]
  ]
  if origin = "E" [
    if route = "left"  and xcor <= 0.3 [
      ifelse turn-target-free? (- lane-offset) ycor [
        set xcor (- lane-offset) set heading 180 set turn-done? true
      ][ set speed 0 set safety-brake? true set near-collision? true ]
      stop
    ]
    if route = "right" and xcor <= 0.3 [
      ifelse turn-target-free? lane-offset ycor [
        set xcor lane-offset set heading 0 set turn-done? true
      ][ set speed 0 set safety-brake? true set near-collision? true ]
      stop
    ]
  ]
  if origin = "W" [
    if route = "left"  and xcor >= -0.3 [
      ifelse turn-target-free? lane-offset ycor [
        set xcor lane-offset set heading 0 set turn-done? true
      ][ set speed 0 set safety-brake? true set near-collision? true ]
      stop
    ]
    if route = "right" and xcor >= -0.3 [
      ifelse turn-target-free? (- lane-offset) ycor [
        set xcor (- lane-offset) set heading 180 set turn-done? true
      ][ set speed 0 set safety-brake? true set near-collision? true ]
      stop
    ]
  ]
end

to-report turn-target-free? [tx ty]
  ;; Không cho xe snap/rẽ vào đúng vị trí đã có xe khác.
  report not any? other cars with [distancexy tx ty < 3.0]
end

to enforce-physical-spacing ;; car procedure
  ;; Nếu lock-resolution đã quyết định cho xe này đi thì không override.
  if in-conflict-zone? and (not local-yield?) and (not safety-brake?) [ stop ]

  ;; Chốt chống chồng xe sau khi move/turn. Không dùng bk, không đẩy xe đi ngược.
  ;; Nếu cùng làn quá sát, xe sau được đặt lại phía sau xe trước một khoảng tối thiểu.
  let ahead get-car-ahead
  if ahead != nobody [
    let min-gap 3.4
    if distance ahead < min-gap [
      set speed 0
      set safety-brake? true
      set near-collision? true
      if distance ahead < 2.6 [
        if heading = 180 [ set ycor ([ycor] of ahead) + min-gap ]
        if heading = 0   [ set ycor ([ycor] of ahead) - min-gap ]
        if heading = 90  [ set xcor ([xcor] of ahead) - min-gap ]
        if heading = 270 [ set xcor ([xcor] of ahead) + min-gap ]
      ]
    ]
  ]

  ;; Nếu vẫn quá gần xe bất kỳ sau khi rẽ, dừng lại. Không xóa xe và không lùi ngược.
  if any? other cars with [distance myself < 2.05] [
    set speed 0
    set safety-brake? true
    set near-collision? true
  ]
end

to-report should-yield? ;; car procedure
  ;; Compatibility reporter cho Greedy/debug. Double DQN không dùng rule này để chọn action.
  if front-gap < (1.2 + speed * 2.8) [ report true ]
  if (dist-to-stop <= 3) and (cross-risk-normalized > 0.65) [ report true ]
  report false
end

to-report may-enter? ;; car procedure
  ;; Pure MARL: môi trường không cấp quyền vào giao lộ.
  ;; Agent tự học từ state/reward; reporter này chỉ giữ để tương thích code cũ.
  report true
end

to-report compute-priority ;; car procedure
  ;; Không dùng priority cứng. Trả về trạng thái conflict-clear để tương thích.
  report not center-occupied?
end





to select-car
  if any? cars [
    ask cars [ set color get-car-default-color self ]
    set selected-car min-one-of cars [distancexy mouse-xcor mouse-ycor]
    ask selected-car [ set color pink ]
  ]
end

to-report get-x-distance
  if selected-car = nobody [ report 0 ]
  report [xcor] of selected-car - mouse-xcor
end

to-report get-y-distance
  if selected-car = nobody [ report 0 ]
  report [ycor] of selected-car - mouse-ycor
end

to-report feasible-actions ;; car procedure
  ;; Pure MARL: không action mask. Giữ reporter để tương thích nếu cần debug.
  report [0 1 2 3]
end

to-report select-action-from-q [qrow] ;; car procedure
  ;; Không dùng trong loop chính. Giữ để tương thích.
  if random-float 1 < get-epsilon [ report random 4 ]
  let best-action 0
  let best-value item 0 qrow
  foreach [1 2 3] [ a ->
    if item a qrow > best-value [
      set best-action a
      set best-value item a qrow
    ]
  ]
  report best-action
end

to-report get-epsilon ;; car procedure
  if marl-mode = "eval" [ report 0 ]
  ifelse member? driving-policy ["Greedy" "Greedy-CL"] [
    report -1
  ][
    report max (list 0.03 (exp-rate / (1 + exp-decay * ticks)))
  ]
end

to-report exploration-action
  ;; Exploration prior cho bài toán lái xe: không phải bộ điều phối giao thông.
  ;; Chỉ áp dụng trong TRAIN khi epsilon-greedy cần hành động ngẫu nhiên.
  ;; EVAL vẫn dùng hoàn toàn Q_network. Mục tiêu là tránh dữ liệu huấn luyện bị
  ;; thống trị bởi hành vi đứng/yield ngẫu nhiên ở giai đoạn đầu.
  let r random-float 1
  if r < 0.52 [ report 0 ]  ;; accelerate
  if r < 0.82 [ report 1 ]  ;; keep
  if r < 0.95 [ report 2 ]  ;; decelerate
  report 3                  ;; yield / wait
end

to-report get-safe-distance ;; car procedure
  report 2 + speed * 8
end

to-report get-car-default-color [aCar]
  let o [origin] of aCar
  if o = "N" [ report sky ]
  if o = "S" [ report blue ]
  if o = "E" [ report orange ]
  report violet
end

to-report get-distance-to-car [aCar]
  ifelse aCar = nobody [ report observation-max ] [ report distance aCar ]
end

to-report get-speed-to-car [aCar]
  ifelse aCar = nobody [ report 0 ] [ report [speed] of aCar ]
end

to-report get-blocking-car ;; car procedure
  let blockers other cars with [distance myself < 1.5]
  ifelse any? blockers [ report min-one-of blockers [distance myself] ] [ report nobody ]
end



to-report get-car-ahead ;; car procedure
  let me self
  let candidates other cars with [same-lane-as? me self and ahead-of? me self]
  ifelse any? candidates [ report min-one-of candidates [distance me] ] [ report nobody ]
end

to-report get-car-behind ;; car procedure
  let me self
  let candidates other cars with [same-lane-as? me self and ahead-of? self me]
  ifelse any? candidates [ report min-one-of candidates [distance me] ] [ report nobody ]
end

to-report get-front-gap ;; car procedure
  let ahead-car get-car-ahead
  ifelse ahead-car = nobody [ report observation-max ] [ report distance ahead-car ]
end

to-report get-side-gap [side-origin] ;; car procedure
  ;; Hybrid side-gap V2:
  ;; - Xe chưa rẽ xong: dùng origin ban đầu để ước lượng traffic cắt ngang.
  ;; - Xe đã rẽ xong nhưng vẫn còn gần conflict zone: dùng heading hiện tại nếu nó còn vuông góc với mình.
  ;; Cách này tránh overestimate risk do origin cũ, nhưng không bỏ sót xe mới rẽ còn nằm sát giao lộ.
  let me self
  let relevant other cars with [
    not leaving-world?
    and not passed-intersection?
    and distancexy 0 0 <= observation-max
    and (
      (origin = side-origin and not turn-done?)
      or (turn-done? and distancexy 0 0 <= (conflict-half-width + 2.0) and perpendicular-heading? heading [heading] of me)
    )
  ]
  ifelse any? relevant [ report min [distance myself] of relevant ] [ report observation-max ]
end

to-report same-lane-as? [a b]
  if ([heading] of a = 180 or [heading] of a = 0) and ([heading] of b = 180 or [heading] of b = 0) [
    report abs ([xcor] of a - [xcor] of b) < 1.70
  ]
  if ([heading] of a = 90 or [heading] of a = 270) and ([heading] of b = 90 or [heading] of b = 270) [
    report abs ([ycor] of a - [ycor] of b) < 1.70
  ]
  report false
end

to-report ahead-of? [ref othercar]
  if [heading] of ref = 180 [ report [ycor] of othercar < [ycor] of ref ]
  if [heading] of ref = 0   [ report [ycor] of othercar > [ycor] of ref ]
  if [heading] of ref = 90  [ report [xcor] of othercar > [xcor] of ref ]
  report [xcor] of othercar < [xcor] of ref
end

to-report get-dist-to-stop-line ;; car procedure
  if passed-intersection? [ report observation-max ]
  if heading = 180 [ report max (list 0 (ycor - stop-line-offset)) ]
  if heading = 0   [ report max (list 0 ((- stop-line-offset) - ycor)) ]
  if heading = 270 [ report max (list 0 (xcor - stop-line-offset)) ]
  report max (list 0 ((- stop-line-offset) - xcor))
end

to-report left-origin-of [o]
  if o = "N" [ report "E" ]
  if o = "S" [ report "W" ]
  if o = "E" [ report "S" ]
  report "N"
end

to-report right-origin-of [o]
  if o = "N" [ report "W" ]
  if o = "S" [ report "E" ]
  if o = "E" [ report "N" ]
  report "S"
end

to-report in-conflict-zone? ;; car procedure
  report (abs xcor <= conflict-half-width) and (abs ycor <= conflict-half-width)
end

to-report passed-intersection? ;; car procedure
  if heading = 180 [ report ycor < (- conflict-half-width) ]
  if heading = 0   [ report ycor > conflict-half-width ]
  if heading = 270 [ report xcor < (- conflict-half-width) ]
  report xcor > conflict-half-width
end

to-report leaving-world? ;; car procedure
  report xcor < min-pxcor or xcor > max-pxcor or ycor < min-pycor or ycor > max-pycor
end

;;==============================================================
;; PHẦN 6 — METRICS & LOGGING
;; train/eval helpers, metrics, CSV log
;;==============================================================

to start-training
  set marl-mode "train"
  user-message "TRAIN mode: mô hình tiếp tục học, epsilon > 0, replay memory và weights được cập nhật."
end

to start-evaluation
  set marl-mode "eval"
  user-message "EVAL mode: epsilon = 0, không cập nhật replay memory/weights; dùng để đo kết quả."
end

to train-dqn [target-ticks]
  set marl-mode "train"
  while [ticks < target-ticks and ticks < simulation-steps] [
    go
  ]
  save
  set dqn-eval-ready? true
  user-message (word "Đã train tới tick " ticks ", memory=" dqn-memory-count ", checkpoint đã lưu.")
end

to train-more-dqn [extra-ticks]
  train-dqn (ticks + extra-ticks)
end

to evaluate-dqn [eval-ticks]
  let old-mode marl-mode
  set marl-mode "eval"

  let start-successes total-successes
  let start-collisions total-collisions
  let start-ticks ticks

  repeat eval-ticks [
    if ticks < simulation-steps [ go ]
  ]

  let eval-successes total-successes - start-successes
  let eval-collisions total-collisions - start-collisions
  let eval-duration max (list 1 (ticks - start-ticks))
  let eval-outcomes eval-successes + eval-collisions
  let eval-success-rate 0
  if eval-outcomes > 0 [ set eval-success-rate eval-successes / eval-outcomes ]

  update-marl-metrics
  log-marl-metrics
  set marl-mode old-mode

  user-message (word "EVAL xong: successes=" eval-successes
                     ", collisions=" eval-collisions
                     ", success-rate=" precision eval-success-rate 3
                     ", throughput=" precision (eval-successes / eval-duration) 4
                     ", avg-travel-time=" precision avg-travel-time 2
                     ", avg-clearance-time=" precision avg-clearance-time 2)
end

to evaluate-dqn-fresh [eval-ticks]
  save
  load
  evaluate-dqn eval-ticks
end

to evaluate-dqn-balanced [eval-ticks]
  let old-mode marl-mode
  set marl-mode "eval"

  set eval-success-N 0
  set eval-success-S 0
  set eval-success-E 0
  set eval-success-W 0
  set eval-collision-N 0
  set eval-collision-S 0
  set eval-collision-E 0
  set eval-collision-W 0

  let start-successes total-successes
  let start-collisions total-collisions
  let start-ticks ticks

  repeat eval-ticks [
    if ticks < simulation-steps [ go ]
  ]

  let eval-successes total-successes - start-successes
  let eval-collisions total-collisions - start-collisions
  let eval-duration max (list 1 (ticks - start-ticks))
  let eval-outcomes eval-successes + eval-collisions
  let eval-success-rate 0
  if eval-outcomes > 0 [ set eval-success-rate eval-successes / eval-outcomes ]

  update-marl-metrics
  log-marl-metrics
  set marl-mode old-mode

  user-message (word "EVAL BALANCED: successes=" eval-successes
                     ", collisions=" eval-collisions
                     ", success-rate=" precision eval-success-rate 3
                     ", throughput=" precision (eval-successes / eval-duration) 4
                     ", avg-travel-time=" precision avg-travel-time 2
                     ", avg-clearance-time=" precision avg-clearance-time 2
                     " | success N/S/E/W=" eval-success-N "/" eval-success-S "/" eval-success-E "/" eval-success-W
                     " | collision N/S/E/W=" eval-collision-N "/" eval-collision-S "/" eval-collision-E "/" eval-collision-W)
end

to update-marl-metrics
  let outcomes total-successes + total-collisions
  ifelse outcomes > 0 [
    set success-rate total-successes / outcomes
    set collision-rate total-collisions / outcomes
  ][
    set success-rate 0
    set collision-rate 0
  ]

  ifelse ticks > 0 [
    set throughput total-successes / ticks
  ][
    set throughput 0
  ]

  ifelse completed-trips > 0 [
    set avg-wait-time total-wait-time / completed-trips
    set avg-travel-time total-transit-time / completed-trips
  ][
    set avg-wait-time 0
    set avg-travel-time 0
  ]

  ifelse completed-clearance-trips > 0 [
    set avg-clearance-time total-clearance-time / completed-clearance-trips
  ][
    set avg-clearance-time 0
  ]
end

to init-marl-log
  ;; Không xóa log khi setup để có thể chạy liên tiếp Low/Medium/High và gom cùng một CSV.
  ;; File phát hành kèm sẵn header mới; nếu file chưa có thì tạo header.
  if not file-exists? marl-log-file [
    file-open marl-log-file
    file-print "tick,mode,policy,traffic_scenario,epsilon,cars,successes,collisions,success_rate,collision_rate,throughput,avg_reward,avg_wait_time,avg_travel_time,avg_clearance_time,shield_interventions,memory_size"
    file-close
  ]
end

to log-marl-metrics
  update-marl-metrics
  let eps precision get-epsilon 5
  let sr precision success-rate 5
  let cr precision collision-rate 5
  let th precision throughput 5
  let ar precision avg-reward 5
  let aw precision avg-wait-time 5
  let avg-travel precision avg-travel-time 5
  let avg-clear precision avg-clearance-time 5
  file-open marl-log-file
  file-print (word ticks "," marl-mode "," driving-policy "," traffic-scenario "," eps "," count cars "," total-successes "," total-collisions "," sr "," cr "," th "," ar "," aw "," avg-travel "," avg-clear "," total-shield-interventions "," dqn-memory-count)
  file-close
end

;;==============================================================
;; PHẦN 7 — SAVE / LOAD / SHIELD TOGGLE
;; checkpoint, nạp trọng số, bật/tắt shield
;;==============================================================

to save
  py:set "ckpt_dir" dqn-checkpoint-dir
  py:set "weights_file" dqn-weights-file
  py:set "target_weights_file" dqn-target-weights-file
  py:set "memory_file" dqn-memory-file
  py:set "saved_ticks" ticks
  py:set "saved_total_collisions" total-collisions
  py:set "saved_total_successes" total-successes
  py:set "saved_total_wait_time" total-wait-time
  py:set "saved_total_reward" total-reward
  py:set "saved_avg_reward" avg-reward
  py:set "saved_total_transit_time" total-transit-time
  py:set "saved_total_clearance_time" total-clearance-time
  py:set "saved_completed_trips" completed-trips
  py:set "saved_completed_clearance_trips" completed-clearance-trips
  py:set "saved_total_shield_interventions" total-shield-interventions
  py:set "saved_mode" marl-mode

  (py:run
    "import os, pickle"
    "os.makedirs(ckpt_dir, exist_ok=True)"
    "Q_network.save_weights(weights_file)"
    "Q_hat_network.save_weights(target_weights_file)"
    "checkpoint = {"
    "    'memory': memory,"
    "    'step': step,"
    "    'ticks': int(saved_ticks),"
    "    'mode': saved_mode,"
    "    'version': 'may2026_shielded_marl_double_dqn_v1',"
    "    'metrics': {"
    "        'total_collisions': int(saved_total_collisions),"
    "        'total_successes': int(saved_total_successes),"
    "        'total_wait_time': float(saved_total_wait_time),"
    "        'total_reward': float(saved_total_reward),"
    "        'avg_reward': float(saved_avg_reward),"
    "        'total_transit_time': float(saved_total_transit_time),"
    "        'total_clearance_time': float(saved_total_clearance_time),"
    "        'completed_trips': int(saved_completed_trips),"
    "        'completed_clearance_trips': int(saved_completed_clearance_trips),"
    "        'total_shield_interventions': int(saved_total_shield_interventions)"
    "    }"
    "}"
    "with open(memory_file, 'wb') as f:"
    "    pickle.dump(checkpoint, f)")

  set dqn-memory-count py:runresult "len(memory)"
  set dqn-eval-ready? true
  user-message (word "Đã lưu Double DQN checkpoint vào thư mục: " dqn-checkpoint-dir ", memory=" dqn-memory-count)
end

to load
  ;; setup lại môi trường và mạng Double DQN trước, sau đó nạp weights/memory.
  ;; Final clean: chỉ nạp checkpoint mới trong thư mục checkpoints/.
  setup

  py:set "weights_file" dqn-weights-file
  py:set "target_weights_file" dqn-target-weights-file
  py:set "memory_file" dqn-memory-file
  let has-checkpoint py:runresult "__import__('os').path.exists(weights_file) and __import__('os').path.exists(memory_file)"
  if not has-checkpoint [
    user-message "Chưa có checkpoint 11D trong thư mục checkpoints/. Hãy train lại bằng train-dqn trước khi eval."
    stop
  ]

  (py:run
    "import pickle, os"
    "Q_network.load_weights(weights_file)"
    "if os.path.exists(target_weights_file):"
    "    Q_hat_network.load_weights(target_weights_file)"
    "else:"
    "    Q_hat_network.set_weights(Q_network.get_weights())"
    "with open(memory_file, 'rb') as f:"
    "    checkpoint = pickle.load(f)"
    "memory = checkpoint.get('memory', [])"
    "step = int(checkpoint.get('step', 0))")

  let saved-ticks py:runresult "int(checkpoint.get('ticks', 0))"
  let metrics-exist py:runresult "'metrics' in checkpoint"
  if metrics-exist [
    set total-collisions py:runresult "int(checkpoint['metrics'].get('total_collisions', 0))"
    set total-successes py:runresult "int(checkpoint['metrics'].get('total_successes', 0))"
    set total-wait-time py:runresult "float(checkpoint['metrics'].get('total_wait_time', 0))"
    set total-reward py:runresult "float(checkpoint['metrics'].get('total_reward', 0))"
    set avg-reward py:runresult "float(checkpoint['metrics'].get('avg_reward', 0))"
    set total-transit-time py:runresult "float(checkpoint['metrics'].get('total_transit_time', 0))"
    set total-clearance-time py:runresult "float(checkpoint['metrics'].get('total_clearance_time', 0))"
    set completed-trips py:runresult "int(checkpoint['metrics'].get('completed_trips', 0))"
    set completed-clearance-trips py:runresult "int(checkpoint['metrics'].get('completed_clearance_trips', 0))"
    set total-shield-interventions py:runresult "int(checkpoint['metrics'].get('total_shield_interventions', 0))"
  ]

  set dqn-memory-count py:runresult "len(memory)"
  set dqn-eval-ready? true
  update-marl-metrics
  reset-ticks
  if saved-ticks > 0 [ tick-advance saved-ticks ]

  user-message (word "Đã nạp Double DQN checkpoint. Tick xấp xỉ=" saved-ticks ", memory=" dqn-memory-count ".")
end

to load-weights-only-silent
  ;; BehaviorSpace dùng procedure này để nạp weights mà không hiện hộp thoại.
  ;; FIX V2: lưu lại traffic-scenario và driving-policy trước khi gọi setup.
  ;; Lý do: setup khởi tạo lại world/Python network; nếu không phục hồi sau setup,
  ;; experiment Low/Medium/High có thể bị chạy theo giá trị mặc định của chooser.
  let requested-scenario traffic-scenario
  let requested-policy driving-policy

  setup

  ;; Khôi phục đúng kịch bản và policy của experiment, rồi điều chỉnh lại số xe.
  set traffic-scenario requested-scenario
  set driving-policy requested-policy
  apply-traffic-scenario
  create-or-remove-cars
  ask cars [ perceive-self ]

  py:set "weights_file" dqn-weights-file
  py:set "target_weights_file" dqn-target-weights-file
  let has-weights py:runresult "__import__('os').path.exists(weights_file)"
  if not has-weights [
    set dqn-eval-ready? false
    print "ERROR: Không tìm thấy Double DQN weights 11D trong checkpoints/. BehaviorSpace Double DQN eval sẽ dừng để tránh sinh kết quả ngẫu nhiên."
    stop
  ]

  (py:run
    "import os"
    "Q_network.load_weights(weights_file)"
    "if os.path.exists(target_weights_file):"
    "    Q_hat_network.load_weights(target_weights_file)"
    "else:"
    "    Q_hat_network.set_weights(Q_network.get_weights())"
    "memory = []"
    "step = 0")

  set marl-mode "eval"
  set dqn-memory-count 0
  set dqn-eval-ready? true
end

to load-weights-only
  ;; Dùng khi reward đã đổi: nạp weights cũ nhưng reset replay memory để fine-tune sạch hơn.
  setup

  py:set "weights_file" dqn-weights-file
  py:set "target_weights_file" dqn-target-weights-file
  let has-weights py:runresult "__import__('os').path.exists(weights_file)"
  if not has-weights [
    user-message "Không tìm thấy weights 11D trong checkpoints/. Hãy train lại checkpoint final trước."
    stop
  ]

  (py:run
    "import os"
    "Q_network.load_weights(weights_file)"
    "if os.path.exists(target_weights_file):"
    "    Q_hat_network.load_weights(target_weights_file)"
    "else:"
    "    Q_hat_network.set_weights(Q_network.get_weights())"
    "memory = []"
    "step = 0")

  set dqn-memory-count 0
  set dqn-eval-ready? true
  user-message "Đã nạp weights 11D và reset replay memory. Dùng train-dqn để fine-tune nếu cần."
end

to enable-shield
  set shield-enabled? true
  user-message "Shield BẬT — kết quả có hỗ trợ safety filter."
end

to disable-shield
  set shield-enabled? false
  print "Shield TẮT — kết quả thuần DQN."
end
@#$#@#$#@
GRAPHICS-WINDOW
250
55
1478
684
-1
-1
20.0
1
10
1
1
1
0
1
0
1
-30
30
-15
15
1
1
1
ticks
30.0

BUTTON
310
15
375
50
NIL
setup
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

BUTTON
380
15
445
50
go
go
T
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

BUTTON
450
15
515
50
go once
go
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

BUTTON
815
15
925
48
select car
select-car
T
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

MONITOR
250
690
340
735
average speed
(mean [speed] of cars with [speed > 0]) * 100
2
1
11

SLIDER
4
155
124
188
number-of-cars
number-of-cars
4
8
8.0
2
1
NIL
HORIZONTAL

PLOT
250
740
645
950
Speed
Time
Speed
0.0
300.0
0.0
0.5
true
true
"" ""
PENS
"average" 1.0 0 -13840069 true "" "plot mean [ speed ] of cars with [speed > 0]"
"max" 1.0 0 -955883 true "" "plot max [ speed ] of cars with [speed > 0]"
"min" 1.0 0 -1184463 true "" "plot min [ speed ] of cars with [speed > 0]"

SLIDER
5
195
125
228
acceleration
acceleration
0.001
0.01
0.005
0.001
1
NIL
HORIZONTAL

SLIDER
130
195
245
228
deceleration
deceleration
0.001
0.1
0.02
0.01
1
NIL
HORIZONTAL

PLOT
1485
105
1890
310
Driver's Patience
Time
Patience
0.0
10.0
0.0
10.0
true
true
"set-plot-y-range 0 max-patience" ""
PENS
"average" 1.0 0 -14439633 true "" "plot mean [ patience ] of cars"
"max" 1.0 0 -955883 true "" "plot max [ patience ] of cars"
"min" 1.0 0 -1184463 true "" "plot min [ patience ] of cars"

BUTTON
930
15
1040
48
follow selected car
follow selected-car
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

BUTTON
1045
15
1155
48
watch selected car
watch selected-car
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

BUTTON
1160
15
1270
48
reset perspective
reset-perspective
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

PLOT
1485
320
1890
525
Vehicles per Lane
Time
Cars
0.0
0.0
0.0
0.0
true
true
"set-plot-y-range (floor (count turtles * 0.4)) (ceiling (count turtles * 0.6))\nforeach range length car-lanes [ i ->\n  create-temporary-plot-pen (word \"Lane \" (i + 1))\n  set-plot-pen-color item i base-colors\n]" "foreach range length car-lanes [ i ->\n  set-current-plot-pen (word \"Lane \" (i + 1))\n  plot count turtles with [ round ycor = item i car-lanes ]\n]"
PENS

SLIDER
5
233
125
266
max-patience
max-patience
10
100
50.0
1
1
NIL
HORIZONTAL

CHOOSER
5
105
245
150
driving-policy
driving-policy
"Double Deep Q-Network" "Greedy"
0

SLIDER
130
156
245
189
number-of-lanes-way
number-of-lanes-way
1
5
5.0
1
1
NIL
HORIZONTAL

SLIDER
5
276
125
309
exp-rate
exp-rate
0
1
1.0
0.01
1
NIL
HORIZONTAL

SLIDER
130
276
245
309
exp-decay
exp-decay
0
0.1
0.001
0.001
1
NIL
HORIZONTAL

SLIDER
4
314
124
347
learning-rate
learning-rate
0
0.01
0.0034
0.0001
1
NIL
HORIZONTAL

SLIDER
129
314
244
347
discount-factor
discount-factor
0.80
0.99
0.98
0.01
1
NIL
HORIZONTAL

MONITOR
1380
690
1475
735
exploration rate
get-epsilon
2
1
11

PLOT
665
740
1075
950
Selected Actions
Time
# Cars
0.0
800.0
0.0
100.0
true
true
"set-plot-y-range 0 number-of-cars" ""
PENS
"accelerate" 1.0 2 -10899396 true "" "plot count cars with [ action = 0 ]"
"decelerate" 1.0 2 -10141563 true "" "plot count cars with [ action = 2 ]"
"stay same" 1.0 2 -1184463 true "" "plot count cars with [ action = 1 ]"
"yield / wait" 1.0 2 -13345367 true "" "plot count cars with [ action = 3 ]"

PLOT
1080
740
1475
950
Reward
Time
reward
0.0
300.0
0.0
1.0
true
true
"" ""
PENS
"average" 1.0 0 -14439633 true "" "plot mean [reward] of cars with [speed > 0]"
"max" 1.0 0 -955883 true "" "plot max [reward] of cars with [speed > 0]"
"min" 1.0 0 -1184463 true "" "plot min [reward] of cars with [speed > 0]"

MONITOR
1080
690
1182
735
average reward
mean [reward] of cars with [speed > 0]
2
1
11

MONITOR
1485
55
1590
100
average patience
mean [ patience ] of cars
2
1
11

MONITOR
665
690
745
735
% accelerate
(count cars with [ action = 0 ]) / number-of-cars * 100
2
1
11

MONITOR
770
690
850
735
% decelerate
(count cars with [ action = 2 ]) / number-of-cars * 100
2
1
11

MONITOR
885
690
965
735
% stay same
(count cars with [ action = 1 ]) / number-of-cars * 100
2
1
11

MONITOR
990
690
1075
735
% yield/wait
(count cars with [ action = 3 ]) / number-of-cars * 100
2
1
11

MONITOR
555
690
645
735
stopped cars
count cars with [speed = 0]
2
1
11

SLIDER
2
355
122
388
batch-size
batch-size
32
128
128.0
32
1
NIL
HORIZONTAL

SLIDER
131
236
247
269
memory-size
memory-size
5000
20000
20000.0
1000
1
NIL
HORIZONTAL

SLIDER
5
397
207
430
simulation-steps
simulation-steps
100
100000
100000.0
1000
1
NIL
HORIZONTAL

SWITCH
4
441
174
474
dynamic-situation?
dynamic-situation?
1
1
-1000

MONITOR
1485
540
1557
585
# collisions
nb-collisions
17
1
11

PLOT
1485
590
1885
770
Number of Collisions
Time
# collisions
0.0
0.0
0.0
0.0
true
true
"" ""
PENS
"collisions" 1.0 0 -2674135 true "" "plot nb-collisions"

BUTTON
545
15
608
48
save
save
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

BUTTON
615
15
678
48
load
load
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

CHOOSER
5
55
245
100
scenario
scenario
"Intersection"
0

CHOOSER
3
481
243
526
traffic-scenario
traffic-scenario
"Low (4 cars)" "Medium (6 cars)" "High (8 cars)"
2

BUTTON
3
534
83
567
low density
set-density-low
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

BUTTON
88
534
168
567
medium
set-density-medium
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

BUTTON
173
534
243
567
high
set-density-high
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

PLOT
1485
780
1885
960
Training Convergence
Time
rate
0.0
100000.0
0.0
1.0
true
true
"set-plot-y-range 0 1" ""
PENS
"success-rate" 1.0 0 -13840069 true "" "plot success-rate"
"collision-rate" 1.0 0 -2674135 true "" "plot collision-rate"

MONITOR
1185
690
1285
735
avg travel
avg-travel-time
2
1
11

MONITOR
1290
690
1375
735
avg clear
avg-clearance-time
2
1
11

MONITOR
1565
540
1665
585
shield count
total-shield-interventions
17
1
11

BUTTON
42
573
129
606
shield OFF
disable-shield
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

BUTTON
132
573
209
606
shield On
enable-shield
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

@#$#@#$#@
## WHAT IS IT?

Đây là phiên bản **Intersection / Shielded Shared-policy Multi-Agent Double DQN** được tái cấu trúc từ repo MARL4AV. Mô hình giữ lại khung NetLogo + Python extension + checkpoint Double DQN, nhưng thay môi trường cao tốc thành **ngã tư 4 hướng không đèn**.

## HOW TO USE IT

1. Mở model.
2. Chọn `scenario = Intersection`.
3. Chọn `traffic-scenario`:
   - `Low (4 cars)`
   - `Medium (6 cars)`
   - `High (8 cars)`
4. Chọn `driving-policy`:
   - `Double Deep Q-Network`: mô hình chính.
   - `Greedy`: baseline rule-based để so sánh.
5. Nhấn `setup` rồi `go`, hoặc dùng các lệnh:
   - `set-density-low setup evaluate-dqn 3000`
   - `set-density-medium setup evaluate-dqn 3000`
   - `set-density-high setup evaluate-dqn 3000`

## REPORT NOTES

- Kiến trúc nên trình bày là **Shielded Shared-policy Multi-Agent Double DQN**.
- `apply-local-ttc-yield-filter`, `apply-conflict-entry-shield`, `apply-local-safety-filter` là lớp an toàn vật lý cục bộ, không phải bộ điều phối trung tâm.
- Khi shield can thiệp, reward phạt agent bằng `safety-brake?` / `near-collision?`, giúp Double DQN học tránh các trạng thái nguy hiểm trước khi shield phải kích hoạt.
- Metric báo cáo chính: `success-rate`, `collision-rate`, `throughput`, `avg-wait-time`, `avg-travel-time`, `avg-clearance-time`, `total-shield-interventions`.
- `Greedy` chỉ dùng để so sánh baseline, không phải mô hình chính của đồ án.
@#$#@#$#@
default
true
0
Polygon -7500403 true true 150 5 40 250 150 205 260 250

airplane
true
0
Polygon -7500403 true true 150 0 135 15 120 60 120 105 15 165 15 195 120 180 135 240 105 270 120 285 150 270 180 285 210 270 165 240 180 180 285 195 285 165 180 105 180 60 165 15

arrow
true
0
Polygon -7500403 true true 150 0 0 150 105 150 105 293 195 293 195 150 300 150

box
false
0
Polygon -7500403 true true 150 285 285 225 285 75 150 135
Polygon -7500403 true true 150 135 15 75 150 15 285 75
Polygon -7500403 true true 15 75 15 225 150 285 150 135
Line -16777216 false 150 285 150 135
Line -16777216 false 150 135 15 75
Line -16777216 false 150 135 285 75

bug
true
0
Circle -7500403 true true 96 182 108
Circle -7500403 true true 110 127 80
Circle -7500403 true true 110 75 80
Line -7500403 true 150 100 80 30
Line -7500403 true 150 100 220 30

butterfly
true
0
Polygon -7500403 true true 150 165 209 199 225 225 225 255 195 270 165 255 150 240
Polygon -7500403 true true 150 165 89 198 75 225 75 255 105 270 135 255 150 240
Polygon -7500403 true true 139 148 100 105 55 90 25 90 10 105 10 135 25 180 40 195 85 194 139 163
Polygon -7500403 true true 162 150 200 105 245 90 275 90 290 105 290 135 275 180 260 195 215 195 162 165
Polygon -16777216 true false 150 255 135 225 120 150 135 120 150 105 165 120 180 150 165 225
Circle -16777216 true false 135 90 30
Line -16777216 false 150 105 195 60
Line -16777216 false 150 105 105 60

car-left
false
0
Polygon -7500403 true true 300 180 279 164 261 144 240 135 226 132 213 106 203 84 185 63 159 50 135 50 75 60 0 150 0 165 0 225 300 225 300 180
Circle -16777216 true false 180 180 90
Circle -16777216 true false 30 180 90
Polygon -16777216 true false 162 80 132 78 134 135 209 135 194 105 189 96 180 89
Circle -7500403 true true 47 195 58
Circle -7500403 true true 195 195 58

car-right
false
0
Polygon -7500403 true true 0 180 21 164 39 144 60 135 74 132 87 106 97 84 115 63 141 50 165 50 225 60 300 150 300 165 300 225 0 225 0 180
Circle -16777216 true false 30 180 90
Circle -16777216 true false 180 180 90
Polygon -16777216 true false 138 80 168 78 166 135 91 135 106 105 111 96 120 89
Circle -7500403 true true 195 195 58
Circle -7500403 true true 47 195 58

car-top
true
0
Polygon -7500403 true true 151 8 119 10 98 25 86 48 82 225 90 270 105 289 150 294 195 291 210 270 219 225 214 47 201 24 181 11
Polygon -16777216 true false 210 195 195 210 195 135 210 105
Polygon -16777216 true false 105 255 120 270 180 270 195 255 195 225 105 225
Polygon -16777216 true false 90 195 105 210 105 135 90 105
Polygon -1 true false 205 29 180 30 181 11
Line -7500403 true 210 165 195 165
Line -7500403 true 90 165 105 165
Polygon -16777216 true false 121 135 180 134 204 97 182 89 153 85 120 89 98 97
Line -16777216 false 210 90 195 30
Line -16777216 false 90 90 105 30
Polygon -1 true false 95 29 120 30 119 11

circle
false
0
Circle -7500403 true true 0 0 300

circle 2
false
0
Circle -7500403 true true 0 0 300
Circle -16777216 true false 30 30 240

cow
false
0
Polygon -7500403 true true 200 193 197 249 179 249 177 196 166 187 140 189 93 191 78 179 72 211 49 209 48 181 37 149 25 120 25 89 45 72 103 84 179 75 198 76 252 64 272 81 293 103 285 121 255 121 242 118 224 167
Polygon -7500403 true true 73 210 86 251 62 249 48 208
Polygon -7500403 true true 25 114 16 195 9 204 23 213 25 200 39 123

cylinder
false
0
Circle -7500403 true true 0 0 300

dot
false
0
Circle -7500403 true true 90 90 120

face happy
false
0
Circle -7500403 true true 8 8 285
Circle -16777216 true false 60 75 60
Circle -16777216 true false 180 75 60
Polygon -16777216 true false 150 255 90 239 62 213 47 191 67 179 90 203 109 218 150 225 192 218 210 203 227 181 251 194 236 217 212 240

face neutral
false
0
Circle -7500403 true true 8 7 285
Circle -16777216 true false 60 75 60
Circle -16777216 true false 180 75 60
Rectangle -16777216 true false 60 195 240 225

face sad
false
0
Circle -7500403 true true 8 8 285
Circle -16777216 true false 60 75 60
Circle -16777216 true false 180 75 60
Polygon -16777216 true false 150 168 90 184 62 210 47 232 67 244 90 220 109 205 150 198 192 205 210 220 227 242 251 229 236 206 212 183

fish
false
0
Polygon -1 true false 44 131 21 87 15 86 0 120 15 150 0 180 13 214 20 212 45 166
Polygon -1 true false 135 195 119 235 95 218 76 210 46 204 60 165
Polygon -1 true false 75 45 83 77 71 103 86 114 166 78 135 60
Polygon -7500403 true true 30 136 151 77 226 81 280 119 292 146 292 160 287 170 270 195 195 210 151 212 30 166
Circle -16777216 true false 215 106 30

flag
false
0
Rectangle -7500403 true true 60 15 75 300
Polygon -7500403 true true 90 150 270 90 90 30
Line -7500403 true 75 135 90 135
Line -7500403 true 75 45 90 45

flower
false
0
Polygon -10899396 true false 135 120 165 165 180 210 180 240 150 300 165 300 195 240 195 195 165 135
Circle -7500403 true true 85 132 38
Circle -7500403 true true 130 147 38
Circle -7500403 true true 192 85 38
Circle -7500403 true true 85 40 38
Circle -7500403 true true 177 40 38
Circle -7500403 true true 177 132 38
Circle -7500403 true true 70 85 38
Circle -7500403 true true 130 25 38
Circle -7500403 true true 96 51 108
Circle -16777216 true false 113 68 74
Polygon -10899396 true false 189 233 219 188 249 173 279 188 234 218
Polygon -10899396 true false 180 255 150 210 105 210 75 240 135 240

house
false
0
Rectangle -7500403 true true 45 120 255 285
Rectangle -16777216 true false 120 210 180 285
Polygon -7500403 true true 15 120 150 15 285 120
Line -16777216 false 30 120 270 120

leaf
false
0
Polygon -7500403 true true 150 210 135 195 120 210 60 210 30 195 60 180 60 165 15 135 30 120 15 105 40 104 45 90 60 90 90 105 105 120 120 120 105 60 120 60 135 30 150 15 165 30 180 60 195 60 180 120 195 120 210 105 240 90 255 90 263 104 285 105 270 120 285 135 240 165 240 180 270 195 240 210 180 210 165 195
Polygon -7500403 true true 135 195 135 240 120 255 105 255 105 285 135 285 165 240 165 195

line
true
0
Line -7500403 true 150 0 150 300

line half
true
0
Line -7500403 true 150 0 150 150

pentagon
false
0
Polygon -7500403 true true 150 15 15 120 60 285 240 285 285 120

person
false
0
Circle -7500403 true true 110 5 80
Polygon -7500403 true true 105 90 120 195 90 285 105 300 135 300 150 225 165 300 195 300 210 285 180 195 195 90
Rectangle -7500403 true true 127 79 172 94
Polygon -7500403 true true 195 90 240 150 225 180 165 105
Polygon -7500403 true true 105 90 60 150 75 180 135 105

plant
false
0
Rectangle -7500403 true true 135 90 165 300
Polygon -7500403 true true 135 255 90 210 45 195 75 255 135 285
Polygon -7500403 true true 165 255 210 210 255 195 225 255 165 285
Polygon -7500403 true true 135 180 90 135 45 120 75 180 135 210
Polygon -7500403 true true 165 180 165 210 225 180 255 120 210 135
Polygon -7500403 true true 135 105 90 60 45 45 75 105 135 135
Polygon -7500403 true true 165 105 165 135 225 105 255 45 210 60
Polygon -7500403 true true 135 90 120 45 150 15 180 45 165 90

square
false
0
Rectangle -7500403 true true 30 30 270 270

square 2
false
0
Rectangle -7500403 true true 30 30 270 270
Rectangle -16777216 true false 60 60 240 240

star
false
0
Polygon -7500403 true true 151 1 185 108 298 108 207 175 242 282 151 216 59 282 94 175 3 108 116 108

target
false
0
Circle -7500403 true true 0 0 300
Circle -16777216 true false 30 30 240
Circle -7500403 true true 60 60 180
Circle -16777216 true false 90 90 120
Circle -7500403 true true 120 120 60

tree
false
0
Circle -7500403 true true 118 3 94
Rectangle -6459832 true false 120 195 180 300
Circle -7500403 true true 65 21 108
Circle -7500403 true true 116 41 127
Circle -7500403 true true 45 90 120
Circle -7500403 true true 104 74 152

triangle
false
0
Polygon -7500403 true true 150 30 15 255 285 255

triangle 2
false
0
Polygon -7500403 true true 150 30 15 255 285 255
Polygon -16777216 true false 151 99 225 223 75 224

truck
false
0
Rectangle -7500403 true true 4 45 195 187
Polygon -7500403 true true 296 193 296 150 259 134 244 104 208 104 207 194
Rectangle -1 true false 195 60 195 105
Polygon -16777216 true false 238 112 252 141 219 141 218 112
Circle -16777216 true false 234 174 42
Rectangle -7500403 true true 181 185 214 194
Circle -16777216 true false 144 174 42
Circle -16777216 true false 24 174 42
Circle -7500403 false true 24 174 42
Circle -7500403 false true 144 174 42
Circle -7500403 false true 234 174 42

turtle
true
0
Polygon -10899396 true false 215 204 240 233 246 254 228 266 215 252 193 210
Polygon -10899396 true false 195 90 225 75 245 75 260 89 269 108 261 124 240 105 225 105 210 105
Polygon -10899396 true false 105 90 75 75 55 75 40 89 31 108 39 124 60 105 75 105 90 105
Polygon -10899396 true false 132 85 134 64 107 51 108 17 150 2 192 18 192 52 169 65 172 87
Polygon -10899396 true false 85 204 60 233 54 254 72 266 85 252 107 210
Polygon -7500403 true true 119 75 179 75 209 101 224 135 220 225 175 261 128 261 81 224 74 135 88 99

wheel
false
0
Circle -7500403 true true 3 3 294
Circle -16777216 true false 30 30 240
Line -7500403 true 150 285 150 15
Line -7500403 true 15 150 285 150
Circle -7500403 true true 120 120 60
Line -7500403 true 216 40 79 269
Line -7500403 true 40 84 269 221
Line -7500403 true 40 216 269 79
Line -7500403 true 84 40 221 269

x
false
0
Polygon -7500403 true true 270 75 225 30 30 225 75 270
Polygon -7500403 true true 30 75 75 30 270 225 225 270
@#$#@#$#@
NetLogo 6.4.0
@#$#@#$#@
@#$#@#$#@
@#$#@#$#@
<experiments>
  <experiment name="density_4_shared_policy_dqn_eval" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "Low (4 cars)" set driving-policy "Double Deep Q-Network" load-weights-only-silent set traffic-scenario "Low (4 cars)" set driving-policy "Double Deep Q-Network" apply-traffic-scenario create-or-remove-cars set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>total-shield-interventions</metric>
    <metric>avg-reward</metric>
    <enumeratedValueSet variable="traffic-scenario">
      <value value="&quot;Low (4 cars)&quot;"/>
    </enumeratedValueSet>
    <enumeratedValueSet variable="driving-policy">
      <value value="&quot;Double Deep Q-Network&quot;"/>
    </enumeratedValueSet>
  </experiment>
  <experiment name="density_6_shared_policy_dqn_eval" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "Medium (6 cars)" set driving-policy "Double Deep Q-Network" load-weights-only-silent set traffic-scenario "Medium (6 cars)" set driving-policy "Double Deep Q-Network" apply-traffic-scenario create-or-remove-cars set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>total-shield-interventions</metric>
    <metric>avg-reward</metric>
    <enumeratedValueSet variable="traffic-scenario">
      <value value="&quot;Medium (6 cars)&quot;"/>
    </enumeratedValueSet>
    <enumeratedValueSet variable="driving-policy">
      <value value="&quot;Double Deep Q-Network&quot;"/>
    </enumeratedValueSet>
  </experiment>
  <experiment name="density_8_shared_policy_dqn_eval" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "High (8 cars)" set driving-policy "Double Deep Q-Network" load-weights-only-silent set traffic-scenario "High (8 cars)" set driving-policy "Double Deep Q-Network" apply-traffic-scenario create-or-remove-cars set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>total-shield-interventions</metric>
    <metric>avg-reward</metric>
    <enumeratedValueSet variable="traffic-scenario">
      <value value="&quot;High (8 cars)&quot;"/>
    </enumeratedValueSet>
    <enumeratedValueSet variable="driving-policy">
      <value value="&quot;Double Deep Q-Network&quot;"/>
    </enumeratedValueSet>
  </experiment>
  <experiment name="density_4_greedy_baseline" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "Low (4 cars)" set driving-policy "Greedy" setup set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>avg-reward</metric>
  </experiment>
  <experiment name="density_6_greedy_baseline" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "Medium (6 cars)" set driving-policy "Greedy" setup set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>avg-reward</metric>
  </experiment>
  <experiment name="density_8_greedy_baseline" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "High (8 cars)" set driving-policy "Greedy" setup set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>avg-reward</metric>
  </experiment>
  <experiment name="density_4_dqn_noshield" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "Low (4 cars)" set driving-policy "Double Deep Q-Network" load-weights-only-silent set traffic-scenario "Low (4 cars)" set driving-policy "Double Deep Q-Network" apply-traffic-scenario create-or-remove-cars disable-shield set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>total-shield-interventions</metric>
  </experiment>
  <experiment name="density_6_dqn_noshield" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "Medium (6 cars)" set driving-policy "Double Deep Q-Network" load-weights-only-silent set traffic-scenario "Medium (6 cars)" set driving-policy "Double Deep Q-Network" apply-traffic-scenario create-or-remove-cars disable-shield set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>total-shield-interventions</metric>
  </experiment>
  <experiment name="density_8_dqn_noshield" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "High (8 cars)" set driving-policy "Double Deep Q-Network" load-weights-only-silent set traffic-scenario "High (8 cars)" set driving-policy "Double Deep Q-Network" apply-traffic-scenario create-or-remove-cars disable-shield set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>total-shield-interventions</metric>
  </experiment>
  <experiment name="density_4_greedy_noshield" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "Low (4 cars)" set driving-policy "Greedy" setup disable-shield set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>total-shield-interventions</metric>
  </experiment>
  <experiment name="density_6_greedy_noshield" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "Medium (6 cars)" set driving-policy "Greedy" setup disable-shield set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>total-shield-interventions</metric>
  </experiment>
  <experiment name="density_8_greedy_noshield" repetitions="3" runMetricsEveryStep="true">
    <setup>set traffic-scenario "High (8 cars)" set driving-policy "Greedy" setup disable-shield set marl-mode "eval"</setup>
    <go>go</go>
    <timeLimit steps="3000"/>
    <metric>success-rate</metric>
    <metric>collision-rate</metric>
    <metric>throughput</metric>
    <metric>avg-wait-time</metric>
    <metric>avg-travel-time</metric>
    <metric>avg-clearance-time</metric>
    <metric>total-shield-interventions</metric>
  </experiment>
</experiments>
@#$#@#$#@
@#$#@#$#@
default
0.0
-0.2 0 0.0 1.0
0.0 1 1.0 0.0
0.2 0 0.0 1.0
link direction
true
0
Line -7500403 true 150 150 90 180
Line -7500403 true 150 150 210 180
@#$#@#$#@
0
@#$#@#$#@
