import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { QuickFixClient } from './client';
import type { QuickFixAdjustments } from '../pkg/quickfix_renderer';

// Mock the Worker API globally
class MockWorker implements Partial<Worker> {
    onmessage: ((this: Worker, ev: MessageEvent) => any) | null = null;
    postMessage(message: any, transferOrOptions?: any) {
        // Echo back messages or handle specific logical mocks
        this.handleMessage(message);
    }
    terminate() { }
    addEventListener(type: string, listener: EventListenerOrEventListenerObject, options?: boolean | AddEventListenerOptions): void { }
    removeEventListener(type: string, listener: EventListenerOrEventListenerObject, options?: boolean | EventListenerOptions): void { }
    dispatchEvent(event: Event): boolean { return true; }
    onerror: ((this: AbstractWorker, ev: ErrorEvent) => any) | null = null;
    onmessageerror: ((this: Worker, ev: MessageEvent) => any) | null = null;

    // Helper to simulate messages coming back from the worker
    emitMessage(data: any) {
        if (this.onmessage) {
            this.onmessage({ data } as MessageEvent);
        }
    }

    // Logic to simulate backend responses
    handleMessage(msg: any) {
        switch (msg.type) {
            case 'INIT':
                setTimeout(() => {
                    this.emitMessage({
                        type: 'INIT_RESULT',
                        payload: { success: true, backend: 'cpu-mock' }
                    });
                }, 10);
                break;
            case 'RENDER':
                const { requestId, width, height } = msg.payload;
                setTimeout(() => {
                    // Return a dummy buffer
                    const buffer = new Uint8Array(width * height * 4).buffer;
                    this.emitMessage({
                        type: 'FRAME_READY',
                        payload: {
                            requestId,
                            imageBitmap: buffer,
                            width,
                            height,
                            timing: 50
                        }
                    });
                }, 20);
                break;
            case 'HEAL_SOURCE':
                this.emitMessage({
                    type: 'RESULT',
                    payload: { requestId: msg.payload.requestId, value: [0.1, 0] }
                });
                break;
            case 'LAYER_MASK':
                this.emitMessage({
                    type: 'ERROR',
                    payload: { requestId: msg.payload.requestId, error: 'There is no such layer' }
                });
                break;
            case 'SET_IMAGE':
                // No response needed for SET_IMAGE in protocol, or maybe just silent acknowledgment
                break;
            case 'DISPOSE':
                break;
        }
    }
}

// @ts-ignore
global.Worker = MockWorker;
// @ts-ignore
global.ImageBitmap = class ImageBitmap { };

describe('QuickFixClient', () => {
    let client: QuickFixClient;

    beforeEach(() => {
        client = new QuickFixClient('worker.js');
    });

    afterEach(() => {
        client.dispose();
    });

    it('initializes successfully', async () => {
        await expect(client.init()).resolves.toBeUndefined();
    });

    it('processes a render request', async () => {
        await client.init();
        const adjustments: QuickFixAdjustments = {};
        const result = await client.render(new ArrayBuffer(100), 10, 10, adjustments);

        expect(result).toBeDefined();
        expect(result.width).toBe(10);
        expect(result.height).toBe(10);
        expect(result.imageBitmap).toBeInstanceOf(ArrayBuffer);
    });

    it('handles multiple concurrent requests correctly', async () => {
        await client.init();
        const adjustments: QuickFixAdjustments = {};

        const p1 = client.render(null, 10, 10, adjustments);
        const p2 = client.render(null, 20, 20, adjustments);

        const [r1, r2] = await Promise.all([p1, p2]);

        expect(r1.width).toBe(10);
        expect(r2.width).toBe(20);
    });

    describe('after a crash of the worker', () => {
        const worker = () => (client as any).worker as MockWorker;
        const crash = {
            'an error event': () =>
                worker().onerror!.call(worker() as any, { message: 'unreachable' } as ErrorEvent),
            'a message': () =>
                worker().emitMessage({ type: 'CRASHED', payload: { error: 'unreachable' } }),
        };

        it.each(Object.entries(crash))('nothing waits any more, told by %s', async (_name, fail) => {
            await client.init();
            const waiting = [client.render(null, 10, 10, {}), client.finalRender(null, 10, 10, {})];
            expect(client.isAlive).toBe(true);
            fail();
            for (const request of waiting) await expect(request).rejects.toThrow('unreachable');
            expect(client.isAlive).toBe(false);
            // New requests neither wait nor reach the worker.
            const send = vi.spyOn(worker(), 'postMessage');
            await expect(client.render(null, 10, 10, {})).rejects.toThrow('unreachable');
            await expect(client.init()).rejects.toThrow('unreachable');
            expect(send).not.toHaveBeenCalled();
        });

        it('a worker that cannot be loaded fails at the start', async () => {
            const start = client.init();
            worker().onerror!.call(worker() as any, {} as ErrorEvent);
            await expect(start).rejects.toThrow('could not be started');
        });
    });

    it('answers questions about the source image', async () => {
        const strokes = [{ points: [0.5, 0.5], radius: 0.1 }];
        await expect(client.healSource(strokes)).resolves.toEqual([0.1, 0]);
        await expect(client.layerMask({}, 3)).rejects.toThrow('There is no such layer');
    });
});
