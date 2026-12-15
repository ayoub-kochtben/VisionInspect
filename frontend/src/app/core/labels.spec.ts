import {
  anomalyLabel,
  progressPercent,
  severityColor,
  severityLabel,
  stepState,
  validateFile,
} from './labels';

describe('labels', () => {
  it('associe les gravités aux couleurs vert / jaune / orange / rouge', () => {
    expect(severityColor('low')).toBe('#4caf50');
    expect(severityColor('medium')).toBe('#ffeb3b');
    expect(severityColor('high')).toBe('#ff9800');
    expect(severityColor('critical')).toBe('#f44336');
    expect(severityColor(null)).toBe('#9e9e9e');
    expect(severityLabel('critical')).toBe('Critique');
    expect(severityLabel(undefined)).toBe('Non classée');
  });

  it('traduit les types d’anomalies', () => {
    expect(anomalyLabel('pothole')).toBe('Nid-de-poule');
    expect(anomalyLabel('manhole_cover')).toBe('manhole cover');
  });

  it('calcule l’état des étapes', () => {
    expect(stepState('vision', 'running', ['vision'], 'classification')).toBe('done');
    expect(stepState('classification', 'running', ['vision'], 'classification')).toBe('active');
    expect(stepState('rag', 'running', ['vision'], 'classification')).toBe('todo');
    expect(stepState('rag', 'failed', ['vision', 'classification'], 'rag')).toBe('failed');
    expect(stepState('report', 'done', [], null)).toBe('done');
  });

  it('calcule le pourcentage d’avancement', () => {
    expect(progressPercent('running', [])).toBe(0);
    expect(progressPercent('running', ['vision', 'classification'])).toBe(40);
    expect(progressPercent('running', ['vision', 'vision'])).toBe(20);
    expect(progressPercent('done', [])).toBe(100);
  });

  it('valide le type et la taille des fichiers', () => {
    const ok = new File(['x'], 'route.jpg', { type: 'image/jpeg' });
    const gif = new File(['x'], 'anim.gif', { type: 'image/gif' });
    const big = new File([new Uint8Array(11 * 1024 * 1024)], 'big.png', { type: 'image/png' });
    expect(validateFile(ok)).toBeNull();
    expect(validateFile(gif)).toContain('Format non supporté');
    expect(validateFile(big)).toContain('10 Mo');
  });
});
