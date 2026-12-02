import android.os.SystemClock;
import android.view.InputDevice;
import android.view.InputEvent;
import android.view.MotionEvent;
import java.lang.reflect.Method;

/**
 * 60fps Android InputManager MotionEvent injector for reliable Unity drag-and-drop.
 *
 * Usage:
 *   CLASSPATH=/data/local/tmp/pvzh_touch.jar app_process /system/bin PvzhTouch drag x1 y1 x2 y2 [durationMs]
 *   CLASSPATH=/data/local/tmp/pvzh_touch.jar app_process /system/bin PvzhTouch hold x y [durationMs]
 */
public class PvzhTouch {
    private static final int INJECT_MODE_ASYNC = 0;

    private static Object inputManager;
    private static Method injectMethod;

    private static void initInputManager() throws Exception {
        Class<?> imClass = Class.forName("android.hardware.input.InputManager");
        Method getInstance = imClass.getDeclaredMethod("getInstance");
        inputManager = getInstance.invoke(null);
        injectMethod = imClass.getMethod("injectInputEvent", InputEvent.class, int.class);
    }

    private static void injectTouch(long downTime, int action, float x, float y, float pressure) throws Exception {
        MotionEvent.PointerProperties[] props = new MotionEvent.PointerProperties[1];
        props[0] = new MotionEvent.PointerProperties();
        props[0].id = 0;
        props[0].toolType = MotionEvent.TOOL_TYPE_FINGER;

        MotionEvent.PointerCoords[] coords = new MotionEvent.PointerCoords[1];
        coords[0] = new MotionEvent.PointerCoords();
        coords[0].x = x;
        coords[0].y = y;
        coords[0].pressure = pressure;
        coords[0].size = 1.0f;

        long now = SystemClock.uptimeMillis();
        MotionEvent ev = MotionEvent.obtain(
            downTime,
            now,
            action,
            1,
            props,
            coords,
            0,
            0,
            1.0f,
            1.0f,
            0,
            0,
            InputDevice.SOURCE_TOUCHSCREEN,
            0
        );
        try {
            injectMethod.invoke(inputManager, ev, INJECT_MODE_ASYNC);
        } finally {
            ev.recycle();
        }
    }

    private static void doDrag(float x1, float y1, float x2, float y2, int durationMs) throws Exception {
        long downTime = SystemClock.uptimeMillis();
        injectTouch(downTime, MotionEvent.ACTION_DOWN, x1, y1, 1.0f);
        Thread.sleep(30);

        float startY = Math.max(0.0f, y1 - 18.0f);
        injectTouch(downTime, MotionEvent.ACTION_MOVE, x1, startY, 1.0f);

        int steps = Math.max(20, durationMs / 16);
        for (int i = 1; i <= steps; i++) {
            float t = (float) i / (float) steps;
            float eased = 1.0f - (float) Math.pow(1.0f - t, 3.0);
            float cx = x1 + (x2 - x1) * eased;
            float cy = startY + (y2 - startY) * eased;
            Thread.sleep(16);
            injectTouch(downTime, MotionEvent.ACTION_MOVE, cx, cy, 1.0f);
        }

        // Hover settle at target so Unity collider locks onto the lane with zero velocity
        for (int i = 0; i < 16; i++) {
            Thread.sleep(16);
            float jitter = (i < 4) ? 0.5f : 0.0f;
            injectTouch(downTime, MotionEvent.ACTION_MOVE, x2 + jitter, y2, 1.0f);
        }

        injectTouch(downTime, MotionEvent.ACTION_UP, x2, y2, 0.0f);
    }

    private static void doHold(float x, float y, int durationMs) throws Exception {
        long downTime = SystemClock.uptimeMillis();
        injectTouch(downTime, MotionEvent.ACTION_DOWN, x, y, 1.0f);
        Thread.sleep(Math.max(100, durationMs));
        injectTouch(downTime, MotionEvent.ACTION_UP, x, y, 0.0f);
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("Usage: PvzhTouch <drag|hold> ...");
            System.exit(2);
        }
        initInputManager();
        String cmd = args[0];
        if ("drag".equals(cmd) && args.length >= 5) {
            float x1 = Float.parseFloat(args[1]);
            float y1 = Float.parseFloat(args[2]);
            float x2 = Float.parseFloat(args[3]);
            float y2 = Float.parseFloat(args[4]);
            int dur = args.length >= 6 ? Integer.parseInt(args[5]) : 650;
            doDrag(x1, y1, x2, y2, dur);
        } else if ("hold".equals(cmd) && args.length >= 3) {
            float x = Float.parseFloat(args[1]);
            float y = Float.parseFloat(args[2]);
            int dur = args.length >= 4 ? Integer.parseInt(args[3]) : 350;
            doHold(x, y, dur);
        } else {
            System.err.println("Invalid arguments");
            System.exit(2);
        }
    }
}
