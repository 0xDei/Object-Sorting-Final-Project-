#include <WiFi.h>
#include <WebSocketsServer.h>
#include <ESP32Servo.h>

// -----------------------------------------------------------------------------
// Wi-Fi: enter the same 2.4 GHz network credentials used by the Python PC.
// -----------------------------------------------------------------------------
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

WebSocketsServer webSocket(81);

// -----------------------------------------------------------------------------
// L298N motor pins
// -----------------------------------------------------------------------------
// Motor A = left wheel
const int ENA = 14;
const int IN1 = 26;
const int IN2 = 27;

// Motor B = right wheel
const int ENB = 32;
const int IN3 = 25;
const int IN4 = 33;

// -----------------------------------------------------------------------------
// Single servo controlling the clamp
// -----------------------------------------------------------------------------
const int CLAMP_SERVO_PIN = 17;

Servo clampServo;

// Adjust these angles to match the clamp mechanism.
// Test with the robot wheels lifted and no object in the clamp first.
const int CLAMP_GRAB_ANGLE = 45;
const int CLAMP_RELEASE_ANGLE = 90;
const unsigned long SERVO_ACTION_SETTLE_MS = 900;

// -----------------------------------------------------------------------------
// Movement calibration
// -----------------------------------------------------------------------------
// The Python controller sends wheel speeds as percentages from -100 to +100.
// Positive means forward for BOTH logical wheels.
//
// Your original sketch drove forward with Motor A positive and Motor B negative,
// so this code compensates by reversing the electrical direction of Motor B.
// If your motors are now wired differently, change this to false.
const bool MOTOR_B_INVERTED = true;

// A timed turn only approximates 360 degrees. Calibrate this value on the floor.
// Increase SEARCH_TURN_MS if the robot turns less than one full rotation.
// Decrease it if the robot turns more than one full rotation.
// setDrive() enforces 100% left / 95% right for all non-zero movement.
// These 100% requests therefore become left=100%, right=95% after enforcement.
const int SEARCH_SPEED_PERCENT = 100;
const unsigned long SEARCH_TURN_MS = 2500;
const unsigned long SEARCH_PAUSE_MS = 120;

const int REVERSE_SPEED_PERCENT = 100;
const unsigned long REVERSE_DURATION_MS = 900;

// -----------------------------------------------------------------------------
// Robot states
// -----------------------------------------------------------------------------
enum RobotMode {
  MODE_STOPPED,
  MODE_SEARCHING,
  MODE_DRIVING,
  MODE_GRABBING,
  MODE_HOLDING,
  MODE_RELEASING,
  MODE_REVERSING
};

RobotMode robotMode = MODE_STOPPED;

bool searchTurning = true;
int searchDirection = 1;
unsigned long searchPhaseStarted = 0;
unsigned long actionStarted = 0;

// -----------------------------------------------------------------------------
// Low-level motor control
// Raw motor values: -100 to +100.
// -----------------------------------------------------------------------------
void setRawMotorA(int speedPercent) {
  speedPercent = constrain(speedPercent, -100, 100);

  if (speedPercent > 0) {
    digitalWrite(IN1, HIGH);
    digitalWrite(IN2, LOW);
  } else if (speedPercent < 0) {
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, HIGH);
  } else {
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, LOW);
  }

  int pwm = map(abs(speedPercent), 0, 100, 0, 255);
  analogWrite(ENA, pwm);
}

void setRawMotorB(int speedPercent) {
  speedPercent = constrain(speedPercent, -100, 100);

  if (speedPercent > 0) {
    digitalWrite(IN3, HIGH);
    digitalWrite(IN4, LOW);
  } else if (speedPercent < 0) {
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, HIGH);
  } else {
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, LOW);
  }

  int pwm = map(abs(speedPercent), 0, 100, 0, 255);
  analogWrite(ENB, pwm);
}

// Fixed motor output for EVERY movement phase (approach, alignment, search,
// and reverse). A zero command remains zero so STOP still works correctly.
const int LEFT_MOTOR_FIXED_SPEED = 100;   // Motor A / left wheel
const int RIGHT_MOTOR_FIXED_SPEED = 95;   // Motor B / right wheel

// Logical differential-drive command. Direction signs come from the requested
// movement, but every non-zero wheel uses its fixed motor magnitude above.
void setDrive(int leftPercent, int rightPercent) {
  leftPercent = constrain(leftPercent, -100, 100);
  rightPercent = constrain(rightPercent, -100, 100);

  if (leftPercent > 0) {
    leftPercent = LEFT_MOTOR_FIXED_SPEED;
  } else if (leftPercent < 0) {
    leftPercent = -LEFT_MOTOR_FIXED_SPEED;
  }

  if (rightPercent > 0) {
    rightPercent = RIGHT_MOTOR_FIXED_SPEED;
  } else if (rightPercent < 0) {
    rightPercent = -RIGHT_MOTOR_FIXED_SPEED;
  }

  int rawRight = MOTOR_B_INVERTED ? -rightPercent : rightPercent;
  setRawMotorA(leftPercent);
  setRawMotorB(rawRight);
}

void stopMotors() {
  setDrive(0, 0);
}

void stopRobot() {
  stopMotors();
  robotMode = MODE_STOPPED;
}

// -----------------------------------------------------------------------------
// Search motion: rotate for one calibrated full-turn duration, pause briefly,
// then repeat in the opposite direction until Python sends another command.
// -----------------------------------------------------------------------------
void beginSearch() {
  robotMode = MODE_SEARCHING;
  searchTurning = true;
  searchDirection = 1;
  searchPhaseStarted = millis();
  setDrive(searchDirection * SEARCH_SPEED_PERCENT,
           -searchDirection * SEARCH_SPEED_PERCENT);
  Serial.println("Search mode started");
}

void updateSearch() {
  if (robotMode != MODE_SEARCHING) {
    return;
  }

  unsigned long now = millis();
  unsigned long elapsed = now - searchPhaseStarted;

  if (searchTurning && elapsed >= SEARCH_TURN_MS) {
    stopMotors();
    searchTurning = false;
    searchPhaseStarted = now;
  } else if (!searchTurning && elapsed >= SEARCH_PAUSE_MS) {
    searchDirection *= -1;
    searchTurning = true;
    searchPhaseStarted = now;
    setDrive(searchDirection * SEARCH_SPEED_PERCENT,
             -searchDirection * SEARCH_SPEED_PERCENT);
  }
}

// -----------------------------------------------------------------------------
// Timed actions and acknowledgements expected by robot_autonomous_cycle.py
// -----------------------------------------------------------------------------
void updateTimedActions() {
  unsigned long now = millis();

  if (robotMode == MODE_GRABBING && now - actionStarted >= SERVO_ACTION_SETTLE_MS) {
    robotMode = MODE_HOLDING;
    webSocket.broadcastTXT("GRABBED");
    Serial.println("Grab sequence complete -> GRABBED");
  }

  if (robotMode == MODE_RELEASING && now - actionStarted >= SERVO_ACTION_SETTLE_MS) {
    robotMode = MODE_STOPPED;
    stopMotors();
    webSocket.broadcastTXT("RELEASED");
    Serial.println("Release sequence complete -> RELEASED");
  }

  if (robotMode == MODE_REVERSING && now - actionStarted >= REVERSE_DURATION_MS) {
    stopMotors();
    robotMode = MODE_STOPPED;
    webSocket.broadcastTXT("REVERSE_DONE");
    Serial.println("Reverse complete -> REVERSE_DONE");
  }
}

// -----------------------------------------------------------------------------
// WebSocket commands from the Python controller:
// SEARCH_OBJECT, SEARCH_QR, DRIVE:left:right, STOP, GRAB, RELEASE, REVERSE
// -----------------------------------------------------------------------------
void handleCommand(const String& cmd) {
  Serial.println("Received: " + cmd);

  if (cmd == "SEARCH_OBJECT" || cmd == "SEARCH_QR") {
    // Python sends each search command once. The ESP32 keeps rotating and
    // repeating calibrated 360-degree sweeps until another command arrives.
    beginSearch();
    return;
  }

  if (cmd == "STOP") {
    // The Python controller sends STOP while it waits for GRABBED and
    // RELEASED acknowledgements. Stop the wheels, but do not cancel those
    // timed servo actions or their acknowledgements.
    stopMotors();
    if (robotMode != MODE_GRABBING && robotMode != MODE_RELEASING) {
      robotMode = MODE_STOPPED;
    }
    Serial.println("Motors stopped");
    return;
  }

  if (cmd.startsWith("DRIVE:")) {
    int firstColon = cmd.indexOf(':');
    int secondColon = cmd.indexOf(':', firstColon + 1);

    if (firstColon < 0 || secondColon < 0) {
      stopRobot();
      webSocket.broadcastTXT("ERROR:BAD_DRIVE_COMMAND");
      return;
    }

    int left = cmd.substring(firstColon + 1, secondColon).toInt();
    int right = cmd.substring(secondColon + 1).toInt();
    left = constrain(left, -100, 100);
    right = constrain(right, -100, 100);

    robotMode = MODE_DRIVING;
    setDrive(left, right);
    Serial.printf("Drive command: left=%d%% right=%d%%\n", left, right);
    return;
  }

  if (cmd == "GRAB") {
    stopMotors();
    clampServo.write(CLAMP_GRAB_ANGLE);
    robotMode = MODE_GRABBING;
    actionStarted = millis();
    Serial.println("Grabbing item...");
    return;
  }

  if (cmd == "RELEASE") {
    stopMotors();
    clampServo.write(CLAMP_RELEASE_ANGLE);
    robotMode = MODE_RELEASING;
    actionStarted = millis();
    Serial.println("Releasing item...");
    return;
  }

  if (cmd == "REVERSE") {
    robotMode = MODE_REVERSING;
    actionStarted = millis();
    setDrive(-REVERSE_SPEED_PERCENT, -REVERSE_SPEED_PERCENT);
    Serial.println("Reversing...");
    return;
  }

  // Tell Python about unsupported commands. Its receiver treats ERROR messages
  // as a reason to stop the robot.
  stopRobot();
  webSocket.broadcastTXT("ERROR:UNKNOWN_COMMAND");
  Serial.println("Unknown command");
}

// -----------------------------------------------------------------------------
// WebSocket event handler
// -----------------------------------------------------------------------------
void webSocketEvent(uint8_t clientNum, WStype_t type,
                    uint8_t * payload, size_t length) {
  if (type == WStype_CONNECTED) {
    Serial.println("Python PC client connected");
    webSocket.sendTXT(clientNum, "ESP32_READY");
  }
  else if (type == WStype_DISCONNECTED) {
    Serial.println("WebSocket client disconnected; stopping for safety");
    stopRobot();
  }
  else if (type == WStype_TEXT) {
    // Copy exactly 'length' bytes; WebSocket payloads are not guaranteed to
    // have a null terminator.
    String message;
    message.reserve(length);
    for (size_t i = 0; i < length; i++) {
      message += static_cast<char>(payload[i]);
    }
    message.trim();
    handleCommand(message);
  }
}

// -----------------------------------------------------------------------------
// Setup and main loop
// -----------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);

  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);

  // ESP32 Arduino core supports analogWrite() on PWM-capable GPIO pins.
  analogWrite(ENA, 0);
  analogWrite(ENB, 0);

  clampServo.setPeriodHertz(50);
  clampServo.attach(CLAMP_SERVO_PIN, 500, 2400);
  clampServo.write(CLAMP_RELEASE_ANGLE);

  stopMotors();

  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print('.');
  }

  Serial.println();
  Serial.print("Connected. ESP32 IP address: ");
  Serial.println(WiFi.localIP());
  Serial.println("Set Python --esp-ip to ws://<ESP32_IP>:81/");

  webSocket.begin();
  webSocket.onEvent(webSocketEvent);
  Serial.println("WebSocket server started on port 81");
}

void loop() {
  webSocket.loop();
  updateSearch();
  updateTimedActions();
}
