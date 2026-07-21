package generator

import "math"

// MovementInfo describes the player's movement state
type MovementInfo struct {
	Moving    bool    `json:"moving"`
	Direction string  `json:"direction"`
	Speed     float64 `json:"speed"`
}

// InferMovement infers WASD movement direction from velocity and yaw
// This matches the original CSDM project's inferMovement logic
func InferMovement(vx, vy float64, yaw float64) MovementInfo {
	speed := math.Sqrt(vx*vx + vy*vy)

	if speed < 10 {
		return MovementInfo{Moving: false, Direction: "静止", Speed: 0}
	}

	moveAngle := math.Atan2(vy, vx) * 180 / math.Pi
	relativeAngle := math.Mod(moveAngle-yaw+360, 360)

	var direction string
	if relativeAngle >= 315 || relativeAngle < 45 {
		direction = "前进(W)"
	} else if relativeAngle >= 45 && relativeAngle < 135 {
		direction = "左移(A)"
	} else if relativeAngle >= 135 && relativeAngle < 225 {
		direction = "后退(S)"
	} else {
		direction = "右移(D)"
	}

	return MovementInfo{
		Moving:    true,
		Direction: direction,
		Speed:     math.Round(speed*10) / 10,
	}
}

// InferAction infers the player's action string from state
// Format: "{posture}-{direction}" e.g. "蹲-前进(W)", "开镜-静止"
func InferAction(isCrouching, isScoped, isDefusing, isPlanting bool, vx, vy float64, yaw float64) string {
	// Priority: special actions first
	if isDefusing {
		return "拆弹"
	}
	if isPlanting {
		return "装弹"
	}

	// Posture
	posture := ""
	if isCrouching {
		posture = "蹲"
	} else if isScoped {
		posture = "开镜"
	}

	// Movement direction
	movement := InferMovement(vx, vy, yaw)

	if posture != "" {
		return posture + "-" + movement.Direction
	}
	return movement.Direction
}
