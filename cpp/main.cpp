#include <raylib.h>

// Force laptops with switchable graphics (NVIDIA Optimus / AMD PowerXpress) to
// run this executable on the dedicated GPU instead of the integrated one.
// These symbols MUST be exported from the .exe itself to take effect.
extern "C" {
    __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
    __declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}

int main() {
    constexpr int screenWidth = 960;
    constexpr int screenHeight = 540;

    SetConfigFlags(FLAG_VSYNC_HINT);
    InitWindow(screenWidth, screenHeight, "fluid_main - raylib demo");

    // IMPORTANT: this raylib (from vcpkg) is built with
    // SUPPORT_CUSTOM_FRAME_CONTROL, so EndDrawing() does NOT present the frame,
    // poll events, or pace the loop. We must drive those manually below:
    //   - SwapScreenBuffer() -> presents the rendered frame (otherwise: black)
    //   - PollInputEvents()  -> input + window close/resize events
    //   - WaitTime()/GetTime() -> our own dt and frame pacing (GetFrameTime()
    //     stays 0 in this build, so we cannot rely on it)
    constexpr double targetFPS = 60.0;

    Vector2 ballPosition{
        static_cast<float>(screenWidth) / 2.0f,
        static_cast<float>(screenHeight) / 2.0f
    };
    Vector2 ballVelocity{260.0f, 190.0f};
    constexpr float ballRadius = 28.0f;

    double previousTime = GetTime();

    while (!WindowShouldClose()) {
        PollInputEvents();

        const double frameStart = GetTime();
        const float deltaTime = static_cast<float>(frameStart - previousTime);
        previousTime = frameStart;

        ballPosition.x += ballVelocity.x * deltaTime;
        ballPosition.y += ballVelocity.y * deltaTime;

        if (ballPosition.x <= ballRadius ||
            ballPosition.x >= screenWidth - ballRadius) {
            ballVelocity.x *= -1.0f;
        }

        if (ballPosition.y <= ballRadius ||
            ballPosition.y >= screenHeight - ballRadius) {
            ballVelocity.y *= -1.0f;
        }

        BeginDrawing();
        ClearBackground(Color{18, 22, 34, 255});

        DrawText("raylib is working!", 32, 28, 32, RAYWHITE);
        DrawText("A tiny bouncing-ball demo", 34, 70, 20, GRAY);
        DrawCircleV(ballPosition, ballRadius, SKYBLUE);
        DrawCircleLines(
            static_cast<int>(ballPosition.x),
            static_cast<int>(ballPosition.y),
            ballRadius,
            RAYWHITE
        );

        EndDrawing();

        // Present the frame to the screen (EndDrawing does not, in this build).
        SwapScreenBuffer();

        // Pace the frame. VSync may already throttle SwapScreenBuffer, but this
        // is a safety cap so the loop never free-runs.
        const double frameTime = GetTime() - frameStart;
        const double waitTime = (1.0 / targetFPS) - frameTime;
        if (waitTime > 0.0) WaitTime(waitTime);
    }

    CloseWindow();
    return 0;
}
