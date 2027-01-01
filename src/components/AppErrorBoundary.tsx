import { Component, type ErrorInfo, type ReactNode } from 'react';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class AppErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'Unexpected rendering error.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Blackjack Lab UI error boundary caught:', error, info);
  }

  render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="mx-auto my-8 max-w-xl rounded-xl border border-[#C81E2B]/35 bg-[#FBF9F4] p-6 text-[#1A1714] shadow-sm dark:border-[#F43F5E]/40 dark:bg-[#0D1A15] dark:text-[#FBF9F4]"
        >
          <h2 className="font-display text-lg font-semibold text-[#C81E2B] dark:text-[#FDA4AF]">
            Blackjack Lab encountered an unexpected error
          </h2>
          <p className="mt-2 font-mono text-xs text-[#5F564B] dark:text-[#9CB0A6]">
            {this.state.message}
          </p>
          <button
            type="button"
            onClick={() => {
              this.setState({ hasError: false, message: '' });
              try {
                window.sessionStorage.removeItem('blackjack_lab_active_tab_v1');
              } catch {
                // ignore
              }
              window.location.reload();
            }}
            className="mt-4 min-h-[40px] rounded-lg bg-[#0B3D2E] px-4 py-2 text-xs font-semibold text-[#FBF9F4] hover:bg-[#082E22] dark:bg-[#135A44] dark:hover:bg-[#186E53]"
          >
            Reload Blackjack Lab
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
