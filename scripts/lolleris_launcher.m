#import <AVFoundation/AVFoundation.h>
#import <Cocoa/Cocoa.h>

static void ensureDirectory(NSString *path) {
    [[NSFileManager defaultManager] createDirectoryAtPath:path
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];
}

static void appendLine(NSFileHandle *log, NSString *line) {
    NSString *text = [line stringByAppendingString:@"\n"];
    [log writeData:[text dataUsingEncoding:NSUTF8StringEncoding]];
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSBundle *bundle = [NSBundle mainBundle];
        NSString *resources = [bundle resourcePath];
        NSString *project = [resources stringByAppendingPathComponent:@"project"];
        NSString *home = NSHomeDirectory();
        NSString *support =
            [home stringByAppendingPathComponent:@"Library/Application Support/Lolleris"];
        NSString *logDir =
            [home stringByAppendingPathComponent:@"Library/Logs/Lolleris"];
        NSString *cacheDir =
            [home stringByAppendingPathComponent:@"Library/Caches/Lolleris/matplotlib"];

        ensureDirectory(support);
        ensureDirectory(logDir);
        ensureDirectory(cacheDir);

        NSString *logPath = [logDir stringByAppendingPathComponent:@"Lolleris.log"];
        if (![[NSFileManager defaultManager] fileExistsAtPath:logPath]) {
            [[NSData data] writeToFile:logPath atomically:YES];
        }
        NSFileHandle *log = [NSFileHandle fileHandleForWritingAtPath:logPath];
        [log seekToEndOfFile];

        [[NSApplication sharedApplication] setActivationPolicy:NSApplicationActivationPolicyRegular];
        [[NSApplication sharedApplication] activateIgnoringOtherApps:YES];

        AVAuthorizationStatus status =
            [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        appendLine(log, [NSString stringWithFormat:@"Camera auth status before request: %ld", (long)status]);

        __block BOOL granted = (status == AVAuthorizationStatusAuthorized);
        if (status == AVAuthorizationStatusNotDetermined) {
            dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                                     completionHandler:^(BOOL ok) {
                                         granted = ok;
                                         dispatch_semaphore_signal(semaphore);
                                     }];
            dispatch_semaphore_wait(
                semaphore,
                dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC));
            appendLine(log, [NSString stringWithFormat:@"Camera auth request result: %@", granted ? @"granted" : @"blocked"]);
        }

        if (!granted) {
            appendLine(log, @"Camera auth blocked before Python launch");
            [[NSWorkspace sharedWorkspace]
                openURL:[NSURL URLWithString:
                    @"x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"]];
            return 2;
        }

        NSString *python =
            @"/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/Resources/Python.app/Contents/MacOS/Python";
        NSString *sitePackages =
            [project stringByAppendingPathComponent:@".venv/lib/python3.9/site-packages"];
        NSString *entrypoint = [project stringByAppendingPathComponent:@"bin_single_window.py"];

        NSTask *task = [[NSTask alloc] init];
        task.launchPath = python;
        task.currentDirectoryPath = project;
        task.arguments = @[entrypoint, @"--backend", @"mediapipe", @"--camera", @"1"];

        NSMutableDictionary *env =
            [[[NSProcessInfo processInfo] environment] mutableCopy];
        env[@"PYTHONUNBUFFERED"] = @"1";
        env[@"PYTHONNOUSERSITE"] = @"1";
        env[@"PYTHONWARNINGS"] = @"ignore:urllib3 v2 only supports OpenSSL";
        env[@"PYTHONPATH"] = [NSString stringWithFormat:@"%@:%@", sitePackages, project];
        env[@"MPLCONFIGDIR"] = cacheDir;
        env[@"GAZE_CONTROL_FILE"] = [support stringByAppendingPathComponent:@"control.txt"];
        env[@"LOLLERIS_NATIVE_REQUEST_FILE"] =
            [support stringByAppendingPathComponent:@"native_request.txt"];
        env[@"LOLLERIS_SUPPORT_DIR"] = support;
        env[@"LOLLERIS_CAMERA_LIST_FILE"] =
            [support stringByAppendingPathComponent:@"cameras.json"];
        env[@"LOLLERIS_LOG_FILE"] = logPath;
        env[@"LOLLERIS_TRAINING_STATE_FILE"] =
            [support stringByAppendingPathComponent:@"training_state.json"];
        env[@"LOLLERIS_PREFERENCES_FILE"] =
            [support stringByAppendingPathComponent:@"preferences.json"];
        env[@"LOLLERIS_SETTINGS_DB_FILE"] =
            [support stringByAppendingPathComponent:@"user_settings.db"];
        task.environment = env;
        task.standardOutput = log;
        task.standardError = log;

        @try {
            appendLine(log, [NSString stringWithFormat:@"Launching independent project: %@", project]);
            [task launch];
            [task waitUntilExit];
            return task.terminationStatus;
        } @catch (NSException *exception) {
            appendLine(log, [NSString stringWithFormat:@"Could not launch Python runtime: %@", exception.reason]);
            return 1;
        }
    }
}
